#pragma once

#include <atomic>
#include <vector>

#include "../common/log.h"
#include "../core/address.h"

namespace FASTER {
namespace agent {

class Histogram {
 public:
  static constexpr uint64_t kPageSize = Address::kMaxOffset + 1; // 32 MiB
  static constexpr uint64_t kMaxMemorySize = 1ULL << 37; // 128 GiB

  Histogram(uint64_t max_memory_size = kMaxMemorySize)
    : max_memory_size_{ max_memory_size }
    , num_pages_{ max_memory_size / kPageSize }
    , version_{ 0 }
  {
    for (uint8_t i = 0; i < 2; i++) {
      histogram_[i] = std::make_unique<std::atomic<uint64_t>[]>(num_pages_);
    }
    cdf_ = std::make_unique<uint64_t[]>(num_pages_);
    BumpEpoch();
  }

  // Add a page distance to the histogram
  void Add(uint64_t page_dist) {
    uint8_t version = version_.load();

    if (page_dist >= num_pages_) {
      histogram_[version][num_pages_ - 1].fetch_add(1, std::memory_order_release);
      log_warn("Histogram::Add(): page_dist (%lu) >= num_pages_ (%lu)", page_dist, num_pages_);
    } else {
      histogram_[version][page_dist].fetch_add(1, std::memory_order_release);
    }
  }

  void BumpEpoch() {
    uint8_t next_version = 1 - version_.load();
    for (uint64_t i = 0; i < num_pages_; i++) {
      histogram_[next_version][i] = 0;
    }
    version_.store(1 - version_.load());
  }

  auto& ComputeCDF() {
    uint8_t old_version = 1 - version_.load();
    cdf_[0] = histogram_[old_version][0].load(std::memory_order_acquire);
    for (uint64_t i = 1; i < num_pages_; i++) {
      cdf_[i] = cdf_[i - 1] + histogram_[old_version][i].load(std::memory_order_acquire);
    }
    /*
    cdf_[num_pages_ - 1] = histogram_[old_version][num_pages_ - 1];
    for (int64_t i = num_pages_ - 2; i >= 0; i--) {
      cdf_[i] = cdf_[i + 1] + histogram_[old_version][i];
    }
    */
    return cdf_;
  }

  void PrintCDF(const std::string& name = "") {
    uint8_t old_version = 1 - version_.load();
    log_rep("CDF Histogram: %s", name.c_str());
    log_rep("==============");
    for (uint64_t i = 0; i < 128; i++) {
      log_rep("[%lu]: %lu", i, cdf_[i]);
    }
  }

 private:
  const uint64_t max_memory_size_;
  const uint64_t num_pages_;

  std::atomic<uint8_t> version_;
  std::unique_ptr<std::atomic<uint64_t>[]> histogram_[2];
  std::unique_ptr<uint64_t[]> cdf_;
};

}
} // namespace FASTER::agent
