// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <atomic>
#include <cassert>
#include <cstdint>

#include "persistent_memory_malloc.h"

namespace FASTER {
namespace core {

typedef void(*CompactCompleteCallback)();

/// State of the active compact-index call.
class CompactState {
 public:
  static constexpr uint64_t kMaxActiveThreads = 4;

  explicit CompactState()
    : callback{ nullptr }
    , old_version{ UINT8_MAX }
    , new_version{ UINT8_MAX }
    , num_chunks{ 0 }
    , num_pending_chunks{ 0 }
    , next_chunk{ 0 }
    , max_active_threads{ 0 }
    , num_active_threads{ 0 } {
  }

  void Initialize(CompactCompleteCallback callback_, uint8_t current_version,
                  uint64_t num_chunks_, uint64_t max_active_threads_ = kMaxActiveThreads) {
    callback = callback_;
    old_version= current_version;
    assert(current_version == 0 || current_version == 1);
    new_version = 1 - current_version;
    num_chunks = num_chunks_;
    num_pending_chunks = num_chunks_;
    next_chunk = 0;
    max_active_threads = max_active_threads_;
    num_active_threads = 0;
  }

  CompactCompleteCallback callback;
  uint8_t old_version;
  uint8_t new_version;
  uint64_t num_chunks;
  std::atomic<uint64_t> num_pending_chunks;
  std::atomic<uint64_t> next_chunk;
  uint64_t max_active_threads;
  std::atomic<uint64_t> num_active_threads;
};

}
} // namespace FASTER::core

