#pragma once
#include <math.h>

namespace ride {
// Clockwise yaw and rightward displacement are positive. No magnetometer.
struct HeadingHold {
  float heading=0, cross=0, integral=0, voltage=0;
  bool turning=false;
  static float clip(float x,float limit) { return fminf(limit,fmaxf(-limit,x)); }
  float update(float dt,float distance,float yawRate,float pitchRate,float roll,
               float pitch,float speed,float turn) {
    if(turn!=0 || turning) {
      *this=HeadingHold{};
      turning=turn!=0;
      return 0;
    }
    // Invert the projected pitch-rate equation used by s3_ride.inc.
    const float rate=(yawRate+sinf(roll)*pitchRate)/fmaxf(.65f,cosf(roll)*cosf(pitch));
    const float step=dt*rate;
    cross=clip(cross+distance*sinf(heading+.5f*step),.15f);
    heading=remainderf(heading+step,6.283185307f);
    const float line=clip(speed/.12f,1.f)*clip(2.f*cross,.10f);
    const float error=heading+line;
    integral=clip(integral+dt*error,.18f);
    voltage=-clip(9.f*error+5.f*integral+1.1f*rate,2.f);
    return error;
  }
};
}
