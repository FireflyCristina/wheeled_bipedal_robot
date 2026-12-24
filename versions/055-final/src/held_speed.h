#pragma once
#include <math.h>
#include <stdint.h>

// CH2 measured endpoints 184 / 1780. Count physical stick time, not ramp time.
struct HeldSpeed {
  int direction=0;
  uint32_t since=0, previous=0;
  float blend=0;

  float update(int raw, float normal, uint32_t now) {
    const int requested=raw<=240 ? 1 : raw>=1760 ? -1 : 0;
    if (requested && direction!=requested && (!direction || normal*direction<=0)) {
      direction=requested;
      blend=0;
      since=previous=now;
    }
    if (!direction) return normal;
    if (normal*direction<=0 && requested!=direction) {
      *this=HeldSpeed{};
      return normal;
    }
    const uint32_t elapsed=now-previous;
    previous=now;
    if (requested!=direction || elapsed>20000u) since=now;
    const uint32_t held=now-since;
    const float step=float(elapsed>20000u ? 5000u : elapsed)/750000.f;
    if (requested==direction && held>=1000000u) {
      blend=fminf(1.f,blend+fminf(step,float(held-1000000u)/750000.f));
      // Keep the timer well below rollover during very long holds.
      if (blend>=1.f) since=now-1750000u;
    } else {
      blend=fmaxf(0.f,blend-step);
      if (!blend && requested!=direction) direction=0;
    }
    // StickRamp still governs braking and direction changes. Full release
    // never has to wait for the high-speed blend to decay.
    const float fast=copysignf(.50f*fminf(1.f,fabsf(normal)/(.35f*725.f/765.f)),normal);
    return normal+blend*(fast-normal);
  }
};
