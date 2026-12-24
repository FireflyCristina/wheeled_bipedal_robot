#pragma once
#include <math.h>
#include <stdint.h>

namespace bench {
constexpr float tau = 6.283185307f;
constexpr float levels[] = {3,4,5,6,6.7f};
constexpr uint32_t stageMs = 3000;
constexpr float rpmLimit = 900;
static_assert(6.7f < 12.f/1.732051f, "Keep SVPWM in the linear range");

// Both fitted encoders previously verified as increasing with electrical phase.
// Fit a constant phase to moving samples in each direction, not the endpoints.
struct Fit {
  float x = 0, y = 0, first = 0, last = 0;
  unsigned count = 0;
  void add(float mechanical, float field, unsigned poles) {
    if (!count++) first = mechanical;
    last = mechanical;
    const float phase = mechanical*poles-field;
    x += cosf(phase);
    y += sinf(phase);
  }
  bool locked() const {
    return count >= 500 && hypotf(x,y) > 0.9f*count;
  }
};
inline bool estimate(const Fit& up, const Fit& down, unsigned poles, float& zero) {
  if (!up.locked() || !down.locked() ||
      fabsf((up.last-up.first)*poles-tau)>1.f ||
      fabsf((down.first-down.last)*poles-tau)>1.f) return false;
  const float a = atan2f(up.y,up.x), b = atan2f(down.y,down.x);
  const float gap = atan2f(sinf(b-a),cosf(b-a));
  if (fabsf(gap)>1.65f) return false;
  zero = fmodf(a+gap/2+tau,tau);
  return isfinite(zero);
}
struct Results {
  float rpm[5]{}, peak = 0, acceleration = 0, volts = 0;
  unsigned complete = 0;
};
struct Meter {
  uint32_t time = 0;
  uint32_t slowUs = 0;
  float angle = 0, prev = 0, sum = 0;
  unsigned samples = 0;
  // 50 ms angular velocity windows average encoder quantization and ripple.
  bool feed(uint32_t now, float position, unsigned stage, unsigned elapsed, Results& out) {
    if (!time) { time = now; angle = position; return true; }
    const uint32_t us = now-time;
    if (us < 50000) return true;
    const float rpm = (position-angle)*60000000.f/(tau*us);
    out.peak = fmaxf(out.peak,rpm);
    out.acceleration = fmaxf(out.acceleration,(rpm-prev)*tau*1e6f/(60.f*us));
    angle = position; time = now; prev = rpm;
    if (elapsed < stageMs-1000) { sum = 0; samples = 0; }
    else { sum += rpm; out.rpm[stage] = sum/++samples; }
    // Allow spin-up only on the first step. A single slow window is not a stall.
    if (rpm>=10 || (stage==1 && elapsed<950)) slowUs=0;
    else slowUs+=us;
    return isfinite(rpm) && rpm > -35 && rpm < rpmLimit && slowUs<250000;
  }
};
}
