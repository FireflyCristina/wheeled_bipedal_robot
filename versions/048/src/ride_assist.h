#pragma once
#include "s3_actor.h"
namespace ride {
struct Assist {
  float trim=0, origin=0;
  bool parked=false;
  float update(const s3actor::Sample& s,float dt,float damping=0.f,float onset=4.5f,int mode=8) {
    const bool neutral=s.speedTarget==0 && s.yawTarget==0;
    if(!parked || !neutral) origin=s.travel;
    parked=neutral;
    const float error=s.travel-origin;
    const float rate=s.pitchRate/s3actor::rad;
    const float p=s.pitch/s3actor::rad-trim;
    if(neutral && fabsf(p)<6 && fabsf(rate)<20 && fabsf(s.right-s.left)<3 &&
       fabsf(s.right+s.left)<10 && fabsf(error)<.18f) {
      const float delta=copysignf(fmaxf(0,fabsf(error)-.005f),error);
      trim=fmaxf(-3,fminf(3,trim+dt*fmaxf(-1.f,fminf(1.f,12.f*delta))));
    }
    // Equal correction leaves the requested differential intact until saturation.
    const float predicted=p+.045f*rate;
    const float catchV=p*predicted>0 ? copysignf(fmaxf(0,fabsf(predicted)-onset),predicted)*.32f : 0;
    const float slow=fmaxf(0.f,1.f-fabsf(s.right+s.left)*.5f/(mode==5?5.f:2.f));
    const float outward=p>0?rate:-rate;
    const float falling=fmaxf(0.f,fminf(1.f,(outward-12.f)/35.f));
    const float large=fmaxf(0.f,fminf(1.f,(fabsf(p)-7.f)/3.f));
    const float boost=mode<5?1.f:fmaxf(mode==7?falling:mode==8?large*falling:0.f,
        slow*fmaxf(0.f,fminf(1.f,1.f+outward/35.f)));
    return .45f*trim-boost*catchV-fmaxf(-1.2f,fminf(1.2f,damping*rate));
  }
};
}
