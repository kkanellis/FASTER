#pragma once

#include <atomic>
#include <condition_variable>
#include <string>
#include <thread>

#include "log.h"

class BackgroundThread {
 public:
  //typedef void (*ThreadFunc)(BackgroundThread* ctx);

  BackgroundThread(const std::string& name_)
    : launched{ false }
    , exit{ false }
    , active{ false }
    , name{ name_ } {
  }

  // The following methods should not be called by this class's thread itself.
  //template <class F, class... Args>
  //void Launch(F&& f, Args&&... args, bool activate = true) {
  template <class F>
  void Launch(F&& f, bool activate = true) {
    if (activate) {
      Resume();
    }
    thread = std::thread(f, this);
    launched = true;
  }

  bool HasLaunched() const {
    return launched;
  }

  void Resume(bool expected_inactive = true) {
    bool is_active = active.load();
    if (!is_active) {
      while(!is_active && active.compare_exchange_strong(is_active, true)) {
        std::this_thread::yield();
      }

      active_cv.notify_one();
    } else if (expected_inactive) {
      log_warn("Background thread [%s] expected to be *inactive* "
                "-- was active instead!", name.c_str());
    }
  }

  void Pause(bool expected_active = true) {
    bool is_active = active.load();
    if (is_active) {
      while(is_active && active.compare_exchange_strong(is_active, false)) {
        std::this_thread::yield();
      }
    } else if (expected_active) {
      log_warn("Background thread [%s] expected to be *active* "
                "-- was inactive instead!", name.c_str());
    }
  }

  void Shutdown() {
    exit.store(true);
    Pause(false);
    if (thread.joinable()) {
      thread.join();
    }
  }

  // The following methods should be called by this class's thread itself.
  bool IsActive() const {
    return active.load();
  }

  bool ShouldExit() const {
    return exit.load();
  }

  void BlockUntilActivation() {
    std::unique_lock<std::mutex> lk{ mtx };
    active_cv.wait(lk, [this]{ return active.load() || exit.load(); });
  }

  std::string name;
  std::thread thread;
  bool launched;

  std::atomic<bool> exit;
  std::atomic<bool> active;
  std::condition_variable active_cv;
  std::mutex mtx;
};

class MonitorThread : public BackgroundThread {
 public:
  MonitorThread(const std::string& name_)
    : BackgroundThread(name_) {
  }

  void BlockUntilNextCheck(const std::chrono::seconds& sleep_duration_secs) {
    std::unique_lock<std::mutex> lk{ this->mtx };
    sleep_cv.wait_for(lk, sleep_duration_secs,
      [this]{ return !active.load() || exit.load(); });
  }
  void BlockUntilNextCheck(const std::chrono::milliseconds& sleep_duration_ms) {
    std::unique_lock<std::mutex> lk{ this->mtx };
    sleep_cv.wait_for(lk, sleep_duration_ms,
      [this]{ return !active.load() || exit.load(); });
  }

  std::condition_variable sleep_cv;
};
