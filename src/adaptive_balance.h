#pragma once
#include <math.h>

namespace ride {
inline float commonAssist(float volts) {
  return fminf(.85f,fmaxf(-.85f,.45f*volts));
}
// Smooth the four motion requests only. CH5 and fault handling stay immediate.
struct StickRamp {
  float value[4]={1000,1000,1000,1000};
  void advance(const int* ch, float dt, int* result, bool fastPivotRelease=false) {
    const float limit=3200.f*fminf(.01f,dt);
    for (int i=0;i<4;i++) {
      const bool release=fastPivotRelease && i==0 && fabsf(ch[0]-1000.f)<=35.f &&
                         fabsf(ch[1]-1000.f)<=35.f && fabsf(value[1]-1000.f)<=35.f;
      const float step=release?2.f*limit:limit;
      value[i]+=fmaxf(-step,fminf(step,ch[i]-value[i]));
      result[i]=int(value[i]+.5f);
    }
  }
};

struct BalancePoint {
  float trim=0, origin=0, previous=0, speed=0, stable=0;
  bool parked=false;

  // Angles in degrees, wheel travel in metres. Keep trim through driving.
  void update(float dt, bool neutral, float travel, float pitch, float rate,
              float right, float left) {
    if (!parked || !neutral || dt<=0 || dt>.015f) {
      origin=previous=travel;
      speed=stable=0;
      parked=neutral;
      return;
    }
    speed+=(travel-previous-speed*dt)/(.2f+dt);
    previous=travel;
    if (fabsf(pitch-trim)>6 || fabsf(rate)>20 || fabsf(right-left)>3 ||
        fabsf(right+left)>10 || fabsf(speed)>.15f) {
      stable=0;
      return;
    }
    stable+=dt;
    if (stable<.3f) return;
    const float error=travel-origin;
    const float position=copysignf(fmaxf(0,fabsf(error)-.005f),error);
    const float change=10*position+5*speed;
    trim=fmaxf(-5.f,fminf(5.f,trim+dt*fmaxf(-1.f,fminf(1.f,change))));
  }

  float recovery(float pitch, float rate, float right, float left) const {
    const float p=pitch-trim;
    const float predicted=p+.045f*rate;
    if (p*predicted<=0) return 0;
    const float outward=p>0?rate:-rate;
    const float slow=fmaxf(0,1-fabsf(right+left)*.25f);
    const float falling=fmaxf(0,fminf(1,(outward-12)/35));
    const float large=fmaxf(0,fminf(1,(fabsf(p)-7)/3));
    const float boost=fmaxf(large*falling,slow*fmaxf(0,fminf(1,1+outward/35)));
    return -boost*copysignf(fmaxf(0,fabsf(predicted)-4.5f),predicted)*.32f;
  }
};
}
