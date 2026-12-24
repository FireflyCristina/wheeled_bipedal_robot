#pragma once
#include <stdint.h>

namespace ride {
constexpr uint32_t recoveryUs = 100000;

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
