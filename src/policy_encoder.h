#pragma once
#include <math.h>
#include <stdint.h>

// Separate from FOC, odometry, adaptive trim and the overspeed check.
// Input is mechanical angle BEFORE direction mapping, in degrees.
struct PolicyEncoder {
  float first=0.f, speed=0.f, previous=0.f;
  uint32_t last=0;
  bool valid=false;

  float update(float degrees, uint32_t now) {
    const uint32_t us=now-last;
    if (valid && us==0) return speed;
    if (!valid || us>100000u) {
      first=speed=0.f;
      valid=true;
    } else {
      const float dt=us*1.e-6f;
      const float delta=remainderf(degrees-previous,360.f)*0.01745329252f;
      first+=(delta-dt*first)/(.0025f+dt);
      speed+=dt*(first-speed)/(.0025f+dt);
    }
    last=now;
    previous=degrees;
    return speed;
  }
};
