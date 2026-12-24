#pragma once
#include <math.h>

// Bias in the heading actor's requested roll, not a change to servo calibration.
// Only straight drive with the CH1/CH4 sticks at rest. Keep 50 Hz leg slew limits.
inline float driveRoll(float rollDeg,float speed,float yaw,float lean,float height) {
  if (yaw!=0.f || lean!=0.f || speed==0.f) return rollDeg;
  // Forward only: increase the correction between 100 and 120 mm.
  // At +0.50 m/s this gives 2.75 to 5 degrees. Keep 053 reverse unchanged.
  const float rise=fminf(1.f,fmaxf(0.f,(height-.100f)/.020f));
  if (speed<0.f && height>=.120f) return rollDeg;
  const float bias=speed>0.f ? (5.5f+4.5f*rise)*speed
                             : 4.5f*speed*fminf(1.f,(.120f-height)/.015f);
  return fmaxf(-12.f,fminf(12.f,rollDeg-bias));
}
