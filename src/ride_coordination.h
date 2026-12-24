#pragma once
#include <math.h>

namespace ride {
struct Coordination {
  float sum=0, previous=0, correction=0;
  static float limit(float x,float bound) {
    return fminf(bound,fmaxf(-bound,x));
  }
  // Positive yaw turns right. Never retain a turn correction into heading hold.
  static float targetRate(float turn,float drive) {
    if(drive!=0) return turn;
    const float stick=turn/1.2f;
    return turn+.55f*stick*fabsf(stick);
  }
  float turn(float dt,float target,float drive,float yawRate,float pitchRate,float roll,float pitch) {
    const bool reset=previous*target<=0 || !(dt>0 && dt<=.015f);
    if(reset || drive!=0) sum=0;
    if(reset) correction=0;
    previous=target;
    if(!target || !(dt>0 && dt<=.015f)) return 0;
    float wanted=0;
    if(drive==0) {
      const float rate=(yawRate+sinf(roll)*pitchRate)/fmaxf(.65f,cosf(roll)*cosf(pitch));
      const float error=targetRate(target,drive)-rate;
      sum=limit(sum+dt*error*18.f,2.6f);
      wanted=limit(1.45f*error+sum,2.9f);
    }
    // Ramp out the existing correction on departure. No moving turn gain.
    correction+=limit(wanted-correction,dt*25.f);
    return correction;
  }
  // Keep a small learned residual around the operator's centre and lean.
  // Reserve both legs' stroke before limiting centre height.
  void step(float dt,float target,float yawRate,float pitchRate,float roll,float pitch,
            float drive,float height,float lean,float heightAction,float rollAction,float* out) {
    out[0]=turn(dt,target,drive,yawRate,pitchRate,roll,pitch);
    if(drive!=0 && target!=0) {
      out[1]=110.f+25.f*heightAction;
      out[2]=12.f*rollAction;
      return;
    }
    const float deg=lean*57.29577951f;
    out[2]=limit(deg+.10f*(12.f*rollAction-deg),12.f);
    const float room=82.5f*fabsf(sinf(out[2]*.01745329252f));
    // Lower the centre gradually at high pivot rates. LegAxis sets the slew.
    const float center=fminf(height*1000.f,135.f-15.f*fabsf(target)/1.2f);
    out[1]=110.f+limit(center+.04f*(110.f+25.f*heightAction-center)-110.f,25.f-room);
  }
};
}
