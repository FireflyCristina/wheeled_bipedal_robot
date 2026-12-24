#pragma once
#include <math.h>
#include <initializer_list>

// 068 only. Calibrated SI samples, body X forward, Y left, Z up.
// Keep the 055/S3 inference path independent of this observation layout.
namespace observer068 {
struct State {
  float pitch=0,roll=0,dp=0,dr=0,yawRate=0;
  float h[2]={.100f,.100f},x[2]={};
  static float limit(float x,float a) { return fmaxf(-a,fminf(a,x)); }
  void imu(float p,float q,float r,float ax,float ay,float az,float dt,float speed) {
    const float sr=sinf(roll),cr=cosf(roll);
    dp=q*cr-r*sr;
    yawRate=-(q*sr+r*cr)/fmaxf(.65f,cosf(pitch));
    dr=p-yawRate*sinf(pitch);
    pitch+=dt*dp;
    roll+=dt*dr;
    const float lateral=limit(speed*yawRate,3.f);
    ay+=lateral*cr;
    az-=lateral*sr;
    const float ep=-atan2f(ax,hypotf(ay,az))-pitch,er=atan2f(ay,az)-roll;
    const bool dynamic=fabsf(ax*ax+ay*ay+az*az-9.81f*9.81f)>11.55f ||
      fabsf(speed)>.06f || fabsf(yawRate)>.2f || fabsf(dp)>.2f ||
      fabsf(dr)>.2f || fmaxf(fabsf(ep),fabsf(er))>.06f;
    const float gain=dt/((dynamic?3.f:.35f)+dt);
    pitch+=gain*limit(ep,.12f);
    roll+=gain*limit(er,.12f);
  }
  // Previous applied setpoints in metres, left then right, once per 5 ms.
  void legs(float hl,float hr,float xl,float xr) {
    h[0]+=.25f*(hl-h[0]); h[1]+=.25f*(hr-h[1]);
    x[0]+=.25f*(xl-x[0]); x[1]+=.25f*(xr-x[1]);
  }
  // Normalized observer slots of a 28-channel frame.
  void fill(float trim,float* frame) const {
    frame[0]=(trim-pitch)/.2f; frame[1]=-dp/2.f;
    frame[2]=roll/.2f; frame[3]=dr/2.f; frame[4]=yawRate/2.f;
    frame[7]=(.5f*(h[0]+h[1])-.1024f)/.035f;
    frame[8]=(h[0]-h[1])/(.165f*.15f);
    frame[18]=(x[0]+x[1])/.010f; frame[19]=(x[0]-x[1])/.010f;
    for(int i: {0,1,2,3,4,7,8,18,19}) frame[i]=limit(frame[i],8.f);
  }
};
}
