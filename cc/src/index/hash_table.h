// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <atomic>
#include <cinttypes>
#include <cstdint>

#include "../core/address.h"
#include "../core/key_hash.h"

#include "hash_bucket.h"

using namespace FASTER::core;

namespace FASTER {
namespace index {


template <class HB>
class HashTableSegment {
 public:
  typedef HB hash_bucket_t;

  HashTableSegment(uint64_t num_buckets, uint64_t alignment, bool allocate = true)
    : buckets_{ nullptr }
    , num_buckets_{ num_buckets }
    , alignment_{ alignment }
  {
    if(allocate) {
      Allocate();
    }
  }

  void Allocate() {
    buckets_ = reinterpret_cast<hash_bucket_t*>(
      core::aligned_alloc(alignment_, num_buckets_ * sizeof(hash_bucket_t)));
    Reset();
  }
  void Free() {
    if(buckets_) {
      aligned_free(buckets_);
      buckets_ = nullptr;
    }
  }
  void Reset() {
    if(buckets_) {
      std::memset(reinterpret_cast<void*>(buckets_), 0, num_buckets_ * sizeof(hash_bucket_t));
    }
  }

  const hash_bucket_t& bucket(uint32_t index) const {
    assert(buckets_ && index < num_buckets_);
    return buckets_[index];
  }
  hash_bucket_t& bucket(uint32_t index) {
    assert(buckets_ && index < num_buckets_);
    return buckets_[index];
  }
  inline hash_bucket_t* data() {
    return buckets_;
  }

  const uint64_t num_buckets() const {
    return num_buckets_;
  }

 private:
  hash_bucket_t* buckets_;
  uint64_t num_buckets_;
  uint64_t alignment_;
};


/// The hash table itself: a sized array of HashBuckets.
template <class D, class HID>
class InternalHashTable {
 public:
  typedef D disk_t;
  typedef typename D::file_t file_t;

  typedef typename HID::key_hash_t key_hash_t;
  typedef typename HID::hash_bucket_t hash_bucket_t;
  static_assert(sizeof(hash_bucket_t) == Constants::kCacheLineBytes,
                "Size of `hash_bucket_t` should be exactly one cache line");

  typedef HashTableSegment<hash_bucket_t> hash_table_segment_t;
  static constexpr uint64_t kSegmentSize = 32UL * (1 << 20UL); // 32 MiB
  static_assert(kSegmentSize >= sizeof(hash_bucket_t));
  static_assert(kSegmentSize % sizeof(hash_bucket_t) == 0);

  static constexpr uint64_t kNumBucketsPerSegment = kSegmentSize / sizeof(hash_bucket_t);
  static_assert(Utility::IsPowerOfTwo(kNumBucketsPerSegment));
  static constexpr size_t kBucketOffsetBits = core::log2(kNumBucketsPerSegment);

  InternalHashTable()
    : ht_segments_{ nullptr }
    , num_segments_{ 0 }
    , num_buckets_{ 0 }
    , disk_{ nullptr }
    , pending_checkpoint_writes_{ 0 }
    , pending_recover_reads_{ 0 }
    , checkpoint_pending_{ false }
    , checkpoint_failed_{ false }
    , recover_pending_{ false }
    , recover_failed_{ false } {
  }

  ~InternalHashTable() {
    Uninitialize();
  }

  inline void Initialize(uint64_t new_num_buckets, uint64_t alignment, bool allocate = true) {
    assert(new_num_buckets < INT32_MAX);
    assert(Utility::IsPowerOfTwo(new_num_buckets));
    assert(new_num_buckets < kNumBucketsPerSegment || new_num_buckets % kNumBucketsPerSegment == 0);
    assert(Utility::IsPowerOfTwo(alignment));
    assert(alignment >= Constants::kCacheLineBytes);

    if(num_buckets_ != new_num_buckets) {
      Uninitialize();
      num_buckets_ = new_num_buckets;
      num_segments_ = (num_buckets_ > kNumBucketsPerSegment) ? num_buckets_ / kNumBucketsPerSegment : 1;
      uint64_t buckets_per_segment = (num_segments_ == 1) ? num_buckets_ : kNumBucketsPerSegment;

      ht_segments_ = reinterpret_cast<hash_table_segment_t*>(
        core::aligned_alloc(Constants::kCacheLineBytes, num_segments_ * sizeof(hash_table_segment_t)));
      for (uint32_t idx = 0; idx < num_segments_; idx++) {
        new (&ht_segments_[idx]) hash_table_segment_t(buckets_per_segment, alignment, allocate);
      }
    }
    for (uint32_t idx = 0; idx < num_segments_; idx++) {
      ht_segments_[idx].Reset();
    }

    // No checkpointing is in progress
    assert(pending_checkpoint_writes_ == 0);
    assert(pending_recover_reads_ == 0);
    assert(checkpoint_pending_ == false);
    assert(checkpoint_failed_ == false);
    assert(recover_pending_ == false);
    assert(recover_failed_ == false);
  }

  inline void Uninitialize() {
    if(ht_segments_) {
      for (uint32_t idx = 0; idx < num_segments_; idx++) {
        ht_segments_[idx].Free();
      }
      aligned_free(ht_segments_);
      ht_segments_ = nullptr;
    }
    num_segments_ = 0;
    num_buckets_ = 0;

    // No checkpointing is in progress
    assert(pending_checkpoint_writes_ == 0);
    assert(pending_recover_reads_ == 0);
    assert(checkpoint_pending_ == false);
    assert(checkpoint_failed_ == false);
    assert(recover_pending_ == false);
    assert(recover_failed_ == false);
  }

  /// Get the bucket specified by the hash.
  inline const hash_bucket_t& bucket(key_hash_t hash) const {
    size_t index = hash.hash_table_index(num_buckets_);
    return ht_segments_[index >> kBucketOffsetBits].bucket(index & (kNumBucketsPerSegment - 1));
  }
  inline hash_bucket_t& bucket(key_hash_t hash) {
    size_t index = hash.hash_table_index(num_buckets_);
    return ht_segments_[index >> kBucketOffsetBits].bucket(index & (kNumBucketsPerSegment - 1));
  }
  /// (Used by GC/Grow and called by unit tests.)
  inline hash_bucket_t& bucket(uint64_t index) {
    assert(index < num_buckets_);
    return ht_segments_[index >> kBucketOffsetBits].bucket(index & (kNumBucketsPerSegment - 1));
  }
  /// (Used by DumpDistribution.)
  inline hash_bucket_t& bucket(uint64_t index) const {
    assert(index < num_buckets_);
    return ht_segments_[index >> kBucketOffsetBits].bucket(index & (kNumBucketsPerSegment - 1));
  }

  // (Used by Grow.)
  inline hash_table_segment_t& segment(uint32_t index) {
    assert(index < num_segments_);
    return ht_segments_[index];
  }
  inline const hash_table_segment_t& segment(uint32_t index) const {
    assert(index < num_segments_);
    return ht_segments_[index];
  }


  inline uint64_t size() const {
    return num_buckets_;
  }
  inline uint64_t num_segments() const {
    return num_segments_;
  }

  // Checkpointing and recovery.
  Status Checkpoint(disk_t& disk, file_t&& file, uint64_t& checkpoint_size);

  template <class RC>
  Status Checkpoint(disk_t& disk, file_t&& file, uint64_t& checkpoint_size, const RC* read_cache);
  inline Status CheckpointComplete(bool wait);

  Status Recover(disk_t& disk, file_t&& file, uint64_t checkpoint_size);
  inline Status RecoverComplete(bool wait);

 private:
  // Checkpointing and recovery.
  class AsyncIoContext : public IAsyncContext {
   public:
    AsyncIoContext(InternalHashTable* table_)
      : table{ table_ }
      , memory{ nullptr } {
    }
    AsyncIoContext(InternalHashTable* table_, hash_bucket_t* memory_)
      : table{ table_ }
      , memory{ memory_ } {
    }

    /// The deep-copy constructor
    AsyncIoContext(AsyncIoContext& other)
      : table{ other.table }
      , memory{ other.memory } {
    }
   protected:
    Status DeepCopy_Internal(IAsyncContext*& context_copy) final {
      return IAsyncContext::DeepCopy_Internal(*this, context_copy);
    }
   public:
    InternalHashTable* table;
    hash_bucket_t* memory; // non-null only when read-cache is enabled
  };

 private:
  hash_table_segment_t* ht_segments_;
  uint32_t num_segments_;
  uint64_t num_buckets_;

  /// State for ongoing checkpoint/recovery.
  disk_t* disk_;
  file_t file_;
  std::atomic<uint64_t> pending_checkpoint_writes_;
  std::atomic<uint64_t> pending_recover_reads_;
  std::atomic<bool> checkpoint_pending_;
  std::atomic<bool> checkpoint_failed_;
  std::atomic<bool> recover_pending_;
  std::atomic<bool> recover_failed_;
};

/// Implementations.
template <class D, class HID>
Status InternalHashTable<D, HID>::Checkpoint(disk_t& disk, file_t&& file, uint64_t& checkpoint_size) {
  auto callback = [](IAsyncContext* ctxt, Status result, size_t bytes_transferred) {
    CallbackContext<AsyncIoContext> context{ ctxt };
    assert(!context->memory);

    if(result != Status::Ok) {
      context->table->checkpoint_failed_ = true;
    }
    if(--context->table->pending_checkpoint_writes_ == 0) {
      result = context->table->file_.Close();
      if(result != Status::Ok) {
        context->table->checkpoint_failed_ = true;
      }
      context->table->checkpoint_pending_ = false;
    }
  };

  disk_ = &disk;
  file_ = std::move(file);

  checkpoint_size = 0;
  checkpoint_failed_ = false;
  assert((num_segments_  > 1 && kSegmentSize % file_.alignment() == 0) ||
         (num_segments_ == 1 && (num_buckets_ * sizeof(hash_bucket_t) % file_.alignment() == 0)));
  assert(!checkpoint_pending_);
  assert(pending_checkpoint_writes_ == 0);
  checkpoint_pending_ = true;
  pending_checkpoint_writes_ = num_segments_;
  uint32_t write_size = (num_segments_ == 1) ? (num_buckets_ * sizeof(hash_bucket_t)) : kSegmentSize;
  for(uint64_t idx = 0; idx < num_segments_; ++idx) {
    AsyncIoContext context{ this };
    RETURN_NOT_OK(file_.WriteAsync(ht_segments_[idx].data(), idx * write_size, write_size,
                                  callback, context));
  }
  checkpoint_size = num_buckets_ * sizeof(hash_bucket_t);
  assert(checkpoint_size == num_segments_ * kSegmentSize);
  return Status::Ok;
}

template <class D, class HID>
template <class RC>
Status InternalHashTable<D, HID>::Checkpoint(disk_t& disk, file_t&& file, uint64_t& checkpoint_size,
                                            const RC* read_cache) {
  auto callback = [](IAsyncContext* ctxt, Status result, size_t bytes_transferred) {
    CallbackContext<AsyncIoContext> context{ ctxt };
    if (context->memory != nullptr) {
      aligned_free(context->memory);
    }
    if(result != Status::Ok) {
      context->table->checkpoint_failed_ = true;
    }
    if(--context->table->pending_checkpoint_writes_ == 0) {
      result = context->table->file_.Close();
      if(result != Status::Ok) {
        context->table->checkpoint_failed_ = true;
      }
      context->table->checkpoint_pending_ = false;
    }
  };

  disk_ = &disk;
  file_ = std::move(file);

  checkpoint_size = 0;
  checkpoint_failed_ = false;
  assert((num_segments_  > 1 && kSegmentSize % file_.alignment() == 0) ||
         (num_segments_ == 1 && (num_buckets_ * sizeof(hash_bucket_t) % file_.alignment() == 0)));
  assert(!checkpoint_pending_);
  assert(pending_checkpoint_writes_ == 0);
  checkpoint_pending_ = true;
  pending_checkpoint_writes_ = num_segments_;
  uint32_t write_size = (num_segments_ == 1) ? (num_buckets_ * sizeof(hash_bucket_t)) : kSegmentSize;
  for(uint64_t idx = 0; idx < num_segments_; ++idx) {
    if (!read_cache) {
      AsyncIoContext context{ this };
      RETURN_NOT_OK(file_.WriteAsync(ht_segments_[idx].data(), idx * write_size, write_size,
                                    callback, context));
    } else {
      hash_bucket_t* buckets_chunk = reinterpret_cast<hash_bucket_t*>(
                                      core::aligned_alloc(file_.alignment(), write_size));
      memcpy(reinterpret_cast<void*>(buckets_chunk), ht_segments_[idx].data(), write_size);

      uint32_t num_chunks = (num_segments_ == 1) ? num_buckets_ : kNumBucketsPerSegment;
      for (uint32_t chunk = 0; chunk < num_chunks; chunk++) {
        read_cache->SkipBucket(&ht_segments_[idx].bucket(chunk));
      }

      AsyncIoContext context{ this, buckets_chunk };
      RETURN_NOT_OK(file_.WriteAsync(buckets_chunk, idx * write_size, write_size,
                                    callback, context));
    }
  }
  checkpoint_size = num_buckets_ * sizeof(hash_bucket_t);
  return Status::Ok;
}

template <class D, class HID>
inline Status InternalHashTable<D, HID>::CheckpointComplete(bool wait) {
  disk_->TryComplete();
  bool complete = !checkpoint_pending_.load();
  while(wait && !complete) {
    disk_->TryComplete();
    complete = !checkpoint_pending_.load();
    std::this_thread::yield();
  }
  if(!complete) {
    return Status::Pending;
  } else {
    return checkpoint_failed_ ? Status::IOError : Status::Ok;
  }
}

template <class D, class HID>
Status InternalHashTable<D, HID>::Recover(disk_t& disk, file_t&& file, uint64_t checkpoint_size) {
  auto callback = [](IAsyncContext* ctxt, Status result, size_t bytes_transferred) {
    CallbackContext<AsyncIoContext> context{ ctxt };
    if(result != Status::Ok) {
      context->table->recover_failed_ = true;
    }
    if(--context->table->pending_recover_reads_ == 0) {
      result = context->table->file_.Close();
      if(result != Status::Ok) {
        context->table->recover_failed_ = true;
      }
      context->table->recover_pending_ = false;
    }
  };

  assert(checkpoint_size > 0);
  assert(checkpoint_size % sizeof(hash_bucket_t) == 0);
  assert(checkpoint_size % Constants::kNumMergeChunks == 0);
  disk_ = &disk;
  file_ = std::move(file);

  recover_failed_ = false;
  uint32_t read_size = static_cast<uint32_t>(checkpoint_size / Constants::kNumMergeChunks);
  uint32_t chunk_size = static_cast<uint32_t>(read_size / sizeof(hash_bucket_t));
  assert(read_size % file_.alignment() == 0);

  Initialize(checkpoint_size / sizeof(hash_bucket_t), file_.alignment());
  assert(!recover_pending_);
  assert(pending_recover_reads_.load() == 0);
  recover_pending_ = true;
  pending_recover_reads_ = Constants::kNumMergeChunks;
  for(uint32_t idx = 0; idx < Constants::kNumMergeChunks; ++idx) {
    AsyncIoContext context{ this };
    RETURN_NOT_OK(file_.ReadAsync(idx * read_size, &bucket(idx * chunk_size), read_size,
                                  callback, context));
  }
  return Status::Ok;
}

template <class D, class HID>
inline Status InternalHashTable<D, HID>::RecoverComplete(bool wait) {
  disk_->TryComplete();
  bool complete = !recover_pending_.load();
  while(wait && !complete) {
    disk_->TryComplete();
    complete = !recover_pending_.load();
    std::this_thread::yield();
  }
  if(!complete) {
    return Status::Pending;
  } else {
    return recover_failed_ ? Status::IOError : Status::Ok;
  }
}

}
} // namespace FASTER::core
