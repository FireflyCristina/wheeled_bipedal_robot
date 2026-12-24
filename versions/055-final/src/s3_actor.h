#pragma once
#include <math.h>
#include <string.h>
#include "s3_weights.h"
#include "heading_hold.h"
#include "v8_config.h"

namespace s3actor {
using namespace s3weights;
constexpr unsigned periodUs = 5000;
constexpr float rad = .01745329252f;

inline void dense(const float* x, int n, const float* w, const float* b, float* y, int m) {
  for(int j=0;j<m;++j) {
    float sum=b[j];
    for(int k=0;k<n;++k) sum+=x[k]*(*w++);
    y[j]=tanhf(sum);
  }
}

inline bool infer(const float* x,float* y) {
  float h[width], z[width];
  for(int i=0;i<inputs;++i) if(!isfinite(x[i])) return false;
  dense(x,inputs,w1,b1,h,width);
  dense(h,width,w2,b2,z,width);
  dense(z,width,w3,b3,y,4);
  for(int i=0;i<4;++i) if(!isfinite(y[i])) return false;
  return true;
}

// SI units in chassis axes, right wheel first. Travel is cumulative mean wheel
// distance in metres, integrated by the encoder owner across angle wraps.
struct Sample {
  float pitch,pitchRate,roll,rollRate,yawRate,right,left;
  float heightLeft,heightRight,travel;
  float speedTarget,yawTarget,heightTarget,rollTarget;
#ifdef S3_HEADING_PROFILE
  float trimRad,dt;
#endif
};
// Keep CH5 and receiver failsafe checks separate. CH3=40 signals RF loss.
inline bool validStickRaw(int value) { return value>=64 && value<=2020; }
// CH4 re-zeroed: center 1014 -> 1190, right 216 -> 392, left 1814 -> 1990.
constexpr int ch4Trim=176;
inline bool mapSticks(const int (&raw)[4],int (&mapped)[4]) {
  for(int i=0;i<4;i++) {
    if(!validStickRaw(raw[i]))return false;
    const int value=raw[i]+(i==3?ch4Trim:0);
    mapped[i]=value<200?200:(value>1800?1800:value);
  }
  return true;
}
// Policy coordinates. The transmitter bias has already been applied before slewing.
inline bool targets(const int* ch, Sample& s) {
  float stick[4];
  for(int i=0;i<4;++i) {
    if(!validStickRaw(ch[i])) return false;
    const float d=ch[i]-1000.f;
    stick[i]=copysignf(fminf(1.f,fmaxf(0.f,(fabsf(d)-35.f)/765.f)),d);
  }
#ifdef S3_HEADING_PROFILE
  s.speedTarget=-.35f*stick[1];
#else
  s.speedTarget=-.1575f*stick[1];
#endif
  s.yawTarget=1.2f*stick[0];
  s.rollTarget=-v8::legRollMaxDeg*rad*stick[3];
  const float room=.001f*v8::legHalfTrackMm*fabsf(sinf(s.rollTarget));
  const float h=.100f+stick[2]*(stick[2]>=0?.035f:.015f);
  s.heightTarget=fmaxf(.085f+room,fminf(.135f-room,h));
  return true;
}
struct Output {
  float rightV,leftV,heightMm,rollDeg;
};
struct Controller {
  float x[inputs]={}, last[4]={0,0,-.4f,0}, anchor=0;
  float steering=0;
#ifdef S3_HEADING_PROFILE
  ride::HeadingHold hold;
  float previousTravel=0, previousSpeed=0, previousTurn=0;
#endif
  unsigned phase=0;
  bool ready=false, moving=false;

  void reset() { *this=Controller{}; }
  bool step(const Sample& s,Output& out) {
    out={};
    const bool drive=s.speedTarget!=0 || s.yawTarget!=0;
    if(!ready || (moving && !drive)) anchor=s.travel;
    const float speed=drive?s.speedTarget:fmaxf(-.15f,fminf(.15f,anchor-s.travel));
    float course=0;
#ifdef S3_HEADING_PROFILE
    if(ready) {
      course=hold.update(s.dt>0 && s.dt<.015f?s.dt:.005f,s.travel-previousTravel,
                         s.yawRate,s.pitchRate,s.roll,s.pitch+s.trimRad,previousSpeed,previousTurn);
      if(s.yawTarget!=0) course=0;
      steering=s.yawTarget==0?hold.voltage:0;
    }
    previousTravel=s.travel;
    previousSpeed=s.speedTarget;
    previousTurn=s.yawTarget;
#endif
    const float values[18]={s.pitch,s.pitchRate,s.roll,s.rollRate,s.yawRate,s.right,s.left,
      .5f*(s.heightLeft+s.heightRight)-.1f,(s.heightLeft-s.heightRight)/.165f,course,
      speed,s.yawTarget,s.heightTarget-.1f,s.rollTarget,last[0],last[1],last[2],last[3]};
    if(!isfinite(s.travel)) { reset(); return false; }
    memmove(x+18,x,(inputs-18)*sizeof(float));
    for(int i=0;i<18;++i) {
      if(!isfinite(values[i])) { reset(); return false; }
      x[i]=fmaxf(-8.f,fminf(8.f,values[i]/norm[i]));
    }
    if(!ready) for(int i=1;i<frames;++i) memcpy(x+18*i,x,18*sizeof(float));
    float a[4];
    if(!infer(x,a)) { reset(); return false; }
    if(phase) { a[2]=last[2]; a[3]=last[3]; }
    phase=(phase+1)%4;
    memcpy(last,a,sizeof(last));
    moving=drive;
    ready=true;
    const float common=6.5f*a[0],room=6.5f-fabsf(common);
    const float diff=fmaxf(-room,fminf(room,6.5f*a[1]+steering));
    out={common-diff,common+diff,110.f+25.f*a[2],v8::legRollMaxDeg*a[3]};
    return true;
  }
};
} // namespace s3actor
