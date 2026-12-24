#pragma once
#include <cmath>
#include <cstdint>

namespace ride {
// A low switch must have been observed after calibration or any trip.
struct Switch {
  bool ready=false;
  bool start(int ch5,bool healthy) {
    if(!healthy || ch5<120 || ch5>1900) { ready=false; return false; }
    if(ch5<400) ready=true;
    if(ch5<=1600 || !ready) return false;
    ready=false;
    return true;
  }
};

struct Level {
  float pitch=0, roll=0;
  bool valid() const {
    return fabsf(pitch)<.27f && fabsf(roll)<.20f;
  }
};

// Joint gravity and gyro estimate. Allow small hand tremor, reject a drift
// across the window by comparing initial and average gravity.
struct Calibration {
  unsigned n=0;
  uint32_t since=0;
  float g[3]={},rate[3]={},variance[3]={},first[3]={};
  float pitch=0,roll=0;
  float gravity=1.f;
  const char* lastReset="none";
  bool done=false;
  void restart(const char* reason) {
    *this={};
    lastReset=reason;
  }
  bool dynamicAcceleration(float squared) const {
    return fabsf(squared/(gravity*gravity)-1.f)>.12f;
  }
  template<class Sample> void add(const Sample& a, const Level* reference=nullptr) {
    if(done) return;
    const float v[]={a.ax,a.ay,a.az},w[]={a.gx,a.gy,a.gz};
    const float magnitude=sqrtf(a.ax*a.ax+a.ay*a.ay+a.az*a.az);
    // Check direction independently of the static scale error of this IMU.
    if(!(magnitude>.88f && magnitude<1.12f)) return restart("gravity");
    const bool posture=reference ? a.az>.65f*magnitude :
        a.az>.90f*magnitude && fabsf(a.ax)<.26f*magnitude && fabsf(a.ay)<.18f*magnitude;
    if(!posture) return restart("posture");
    if(!n) since=a.timestamp;
    ++n;
    for(int i=0;i<3;i++) {
      if(!(fabsf(w[i])<12.f)) return restart("rate");
      if(n>25 && fabsf(v[i]-g[i])>.055f) return restart("motion");
      g[i]+=(v[i]-g[i])/n;
      if(n<=25) first[i]=g[i];
      const float d=w[i]-rate[i];
      rate[i]+=d/n;
      variance[i]+=d*(w[i]-rate[i]);
    }
    if(n<500 || a.timestamp-since<2000000) return;
    for(int i=0;i<3;i++) {
      if(variance[i]/(n-1)>6.25f) return restart("variance");
      if(fabsf(rate[i])>5) return restart("bias");
      if(fabsf(first[i]-g[i])>.018f) return restart("drift");
    }
    gravity=sqrtf(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]);
    pitch=atan2f(g[0],hypotf(g[1],g[2]));
    roll=atan2f(g[1],g[2]);
    if(reference) { pitch=reference->pitch; roll=reference->roll; }
    done=true;
  }
};
}
