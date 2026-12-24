#pragma once
#include <stdint.h>

namespace ride {
constexpr uint32_t recoveryUs = 100000;
constexpr uint32_t focWatchdogUs = 20000;
inline bool focExpired(uint32_t now,uint32_t stamp) {
  return uint32_t(now-stamp)>=focWatchdogUs;
}

// The timer starts at the first failed transaction, including across micros() wrap.
struct WriteRecovery {
  uint32_t since = 0;
  bool pending = false;
  bool expired(uint32_t now) const {
    return pending && now-since >= recoveryUs;
  }
  void failed(uint32_t now) {
    if (!pending) since=now;
    pending=true;
  }
};
}
