#pragma once
#include <math.h>

// Positive diff commands a right turn. Keep the existing common-voltage priority.
inline float pivotTrim(float speedTarget,float yawTarget) {
  if (speedTarget!=0.f || yawTarget==0.f) return 0.f;
  if (yawTarget<0.f) return -.65f*fminf(1.f,-yawTarget/1.2f);
  // Effective stick, extra differential volts. Inverse fit for ~67 deg/s at full stick.
  static constexpr float curve[][2]={
    {0,0},{.05f,.78f},{.10f,1.02f},{.20f,1.29f},{.30f,1.49f},
    {.40f,1.67f},{.50f,1.81f},{.60f,1.84f},{.70f,1.69f},
    {.80f,1.39f},{.85f,1.24f},{.90f,1.11f},{.95f,1.01f},{1,.90f}
  };
  const float x=yawTarget/1.2f;
  for(unsigned i=1;i<sizeof(curve)/sizeof(curve[0]);++i){
    const auto& a=curve[i-1];
    const auto& b=curve[i];
    if(x<=b[0]) return a[1]+(x-a[0])/(b[0]-a[0])*(b[1]-a[1]);
  }
  return .90f;
}
