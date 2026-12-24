#pragma once

#include <Arduino.h>
#include "v8_config.h"

inline bool servoRangesConfigured() {
  for (unsigned i = 0; i < 4; ++i) {
    const auto& range = v8::servoRanges[i];
    const float change = range.angleAtMaxPulse - range.angleAtMinPulse;
    if (range.minPulseUs < 500 || range.maxPulseUs > 2500 ||
        range.minPulseUs >= range.maxPulseUs || !isfinite(change) ||
        change * v8::angleSignByLeg[i] <= 0) {
      return false;
    }
  }
  return true;
}

inline bool legAngles(float x, float y, float& front, float& rear) {
  // Origin midway between pivots. Positive x forward, positive y down.
  constexpr float crank = 60, link = 100, baseSpacing = 40;
  // Reject near-collinear links within 10 degrees of either singularity.
  constexpr float minSine = 0.17364818f;
  struct LinkVector { float x, y; };
  LinkVector fromFront, fromRear;
  const auto joint = [&](float dx, float branch, float& angle, LinkVector& distal) {
    const float distance = hypotf(dx, y);
    if (!(distance > link - crank && distance < link + crank)) return false;
    const float cosine = (distance * distance + crank * crank - link * link) /
                         (2 * crank * distance);
    const float radians = atan2f(y, dx) + branch * acosf(cosine);
    angle = radians * RAD_TO_DEG;
    const float ux = cosf(radians), uy = sinf(radians);
    distal = {dx - crank * ux, y - crank * uy};
    return fabsf(ux * distal.y - uy * distal.x) > minSine * link;
  };
  if (!joint(x - baseSpacing / 2, -1, front, fromFront) ||
      !joint(x + baseSpacing / 2, 1, rear, fromRear)) return false;
  rear = 180.0f - rear;
  if (front < v8::legAngleMinDeg || front > v8::legAngleMaxDeg ||
      rear < v8::legAngleMinDeg || rear > v8::legAngleMaxDeg) return false;
  return fabsf(fromFront.x * fromRear.y - fromFront.y * fromRear.x) > minSine * link * link;
}

// Endpoints are in the uncorrected servo frame. Shift both geometric stops
// into that frame, then intersect with the measured hard travel.
struct ServoWindow {
  float offset, low, high;
};

inline bool servoWindow(const v8::ServoRange& range, float mounting, float trim,
                        ServoWindow& limits) {
  if (!isfinite(mounting) || !isfinite(trim) || fabsf(trim) > v8::maxLegTrimDeg ||
      !isfinite(range.angleAtMinPulse) || !isfinite(range.angleAtMaxPulse) ||
      range.angleAtMinPulse == range.angleAtMaxPulse ||
      range.minPulseUs >= range.maxPulseUs) return false;
  limits.offset = mounting + trim;
  limits.low = fmaxf(v8::legAngleMinDeg + limits.offset,
                     fminf(range.angleAtMinPulse, range.angleAtMaxPulse));
  limits.high = fminf(v8::legAngleMaxDeg + limits.offset,
                      fmaxf(range.angleAtMinPulse, range.angleAtMaxPulse));
  return limits.low < limits.high;
}

inline bool servoPulse(const v8::ServoRange& range, float angle, float trim, uint16_t& pulse,
                       float mounting = 0) {
  ServoWindow limits;
  if (!servoWindow(range, mounting, trim, limits) || !isfinite(angle) ||
      angle < v8::legAngleMinDeg || angle > v8::legAngleMaxDeg) return false;
  const float target = angle + limits.offset;
  if (target < limits.low || target > limits.high) return false;
  const float span = range.angleAtMaxPulse - range.angleAtMinPulse;
  const float fraction = (target - range.angleAtMinPulse) / span;
  if (!(fraction >= 0 && fraction <= 1)) return false;
  pulse = lroundf(range.minPulseUs + fraction * (range.maxPulseUs - range.minPulseUs));
  return true;
}

inline bool legTargets(float height, float roll, float& left, float& right) {
  if (!isfinite(height) || !isfinite(roll) || fabsf(roll) > v8::legRollMaxDeg ||
      height < v8::legMinMm || height > v8::legMaxMm) {
    return false;
  }
  const float available = fminf(height - v8::legMinMm, v8::legMaxMm - height);
  const float requested = v8::legHalfTrackMm * sinf(roll * DEG_TO_RAD);
  const float offset = fminf(available, fmaxf(-available, requested));
  left = height + offset;
  right = height - offset;
  return true;
}

inline bool pairPulses(float left, float right, uint16_t (&pulses)[4],
                       const float (&trim)[4]) {
  if (!isfinite(left) || !isfinite(right) ||
      left < v8::legMinMm || left > v8::legMaxMm ||
      right < v8::legMinMm || right > v8::legMaxMm) return false;
  float angle[4];
  if (!servoRangesConfigured() || !legAngles(0, left, angle[0], angle[1]) ||
      !legAngles(0, right, angle[2], angle[3])) {
    return false;
  }
  for (unsigned i = 0; i < 4; ++i) {
    if (!servoPulse(v8::servoRanges[i], angle[i], trim[i], pulses[i])) return false;
  }
  return true;
}

inline bool legPulses(float height, float roll, uint16_t (&pulses)[4],
                      const float (&trim)[4] = v8::defaultLegTrimDeg) {
  float left, right;
  return legTargets(height, roll, left, right) && pairPulses(left, right, pulses, trim);
}

// One update per 20 ms PWM frame. Velocity is stored as mm per frame.
struct LegAxis {
  float position = v8::legHomeMm;
  float velocity = 0;

  void advance(float target) {
    constexpr float dt = v8::legPeriodUs * 1e-6f;
    constexpr float vmax = v8::legSpeedMmS * dt;
    constexpr float accel = v8::legAccelMmS2 * dt * dt;
    const float delta = target - position;
    // In n frames, a braking ramp covers n*v - n*(n-1)*accel/2.
    const float n = fmaxf(1, ceilf((sqrtf(1 + 8 * fabsf(delta) / accel) - 1) / 2));
    const float brake = fabsf(delta) / n + (n - 1) * accel / 2;
    const float wanted = copysignf(fminf(vmax, brake), delta);
    velocity += fminf(accel, fmaxf(-accel, wanted - velocity));
    position = fminf(v8::legMaxMm, fmaxf(v8::legMinMm, position + velocity));
  }
};

struct LegMotion {
  LegAxis left, right;

  bool advance(float height, float roll, uint16_t (&pulses)[4],
               const float (&trim)[4] = v8::defaultLegTrimDeg) {
    float l, r;
    if (!legTargets(height, roll, l, r)) return false;
    left.advance(l);
    right.advance(r);
    return pairPulses(left.position, right.position, pulses, trim);
  }
};
