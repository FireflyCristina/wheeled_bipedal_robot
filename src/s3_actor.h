#pragma once
#include <math.h>
#include <string.h>
#include "s3_weights.h"
#include "heading_hold.h"
#ifdef S3_TURN_BOOST_V
#if !defined(S3_HEADING_PROFILE) || defined(S3_COORDINATED)
#error "Turn boost requires the unassisted heading profile"
#endif
#include "turn_boost.h"
#endif
#ifdef S3_COORDINATED
#include "ride_coordination.h"
#endif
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
// Valid and fresh CH1..4 after receiver checks.
inline bool targets(const int* ch, Sample& s) {
  float stick[4];
  for(int i=0;i<4;++i) {
    if(ch[i]<120 || ch[i]>1900) return false;
    const float d=ch[i]-1000.f;
    stick[i]=copysignf(fminf(1.f,fmaxf(0.f,(fabsf(d)-35.f)/765.f)),d);
  }
#ifdef S3_HEADING_PROFILE
#ifdef S3_SPEED_LIMIT_MPS
  s.speedTarget=-S3_SPEED_LIMIT_MPS*stick[1];
#else
  s.speedTarget=-.35f*stick[1];
#endif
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
#ifdef S50_TRACE
  float network[4]={};
#endif
  float x[inputs]={}, last[4]={0,0,-.4f,0}, anchor=0;
  float steering=0;
#ifdef S3_HEADING_PROFILE
  ride::HeadingHold hold;
#ifdef S3_COORDINATED
  ride::Coordination coordination;
#endif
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
#ifdef S3_TURN_BOOST_V
    if(s.yawTarget!=0)
      steering=ride::turnBoost(S3_TURN_BOOST_V,s.yawTarget,s.heightTarget,s.rollTarget,
                               s.heightLeft,s.heightRight);
#endif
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
#ifdef S50_TRACE
    memcpy(network,a,sizeof(network));
#endif
    if(phase) { a[2]=last[2]; a[3]=last[3]; }
    phase=(phase+1)%4;
    memcpy(last,a,sizeof(last));
    moving=drive;
    ready=true;
    const float common=6.5f*a[0],room=6.5f-fabsf(common);
    float height=110.f+25.f*a[2], roll=v8::legRollMaxDeg*a[3];
#ifdef S3_COORDINATED
    float corrected[3];
    coordination.step(s.dt,s.yawTarget,s.yawRate,s.pitchRate,s.roll,s.pitch+s.trimRad,
                      s.speedTarget,s.heightTarget,s.rollTarget,a[2],a[3],corrected);
    steering+=corrected[0];
    height=corrected[1];
    roll=corrected[2];
#endif
    const float diff=fmaxf(-room,fminf(room,6.5f*a[1]+steering));
    out={common-diff,common+diff,height,roll};
    return true;
  }
};
} // namespace s3actor
