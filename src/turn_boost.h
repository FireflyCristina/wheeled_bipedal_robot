#pragma once
#include <math.h>

namespace ride {
// Extra differential only, in volts. Taper on both requested and current posture.
inline float turnBoost(float peak, float yaw, float height, float lean,
                       float left, float right) {
  if (yaw == 0.f) return 0.f;
  const float high = fmaxf(height, .5f*(left+right));
  const float tilt = fmaxf(fabsf(lean), fabsf(left-right)/.165f);
  const float margin = fminf((.118f-high)/.013f, (.14f-tilt)/.10f);
  return peak*(yaw/1.2f)*fmaxf(0.f,fminf(1.f,margin));
}
}
