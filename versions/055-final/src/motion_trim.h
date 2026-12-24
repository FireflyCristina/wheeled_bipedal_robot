#pragma once
#include "drive_roll.h"
#include "pivot_trim.h"

namespace ride {
inline float smooth01(float x) {
  x=fmaxf(0.f,fminf(1.f,x));
  return x*x*(3.f-2.f*x);
}
inline float approach(float value,float goal,float dt,float tau,float rate) {
  const float delta=(goal-value)*dt/(tau+dt);
  return value+fminf(rate*dt,fmaxf(-rate*dt,delta));
}
inline float heightMap(float h,float low,float mid,float high) {
  return h<115.f ? low+(mid-low)*smooth01((h-85.f)/30.f)
                 : mid+(high-mid)*smooth01((h-115.f)/20.f);
}
// CH3 after stick slew, before reserving the room for active lean.
inline float requestedHeight(int ch) {
  const float d=ch-1000.f;
  const float u=fminf(1.f,fmaxf(0.f,(fabsf(d)-35.f)/765.f));
  return 100.f+u*(d>=0?35.f:-15.f);
}
struct MotionTrim {
  float leg=0,pivot=0,holdWeight=1,lastHold=0,heading=0;
  bool turning=false;
  void update(float dt,float speed,float yaw,float leanDeg,float h,float hold) {
    if(!(dt>0 && dt<=.015f))dt=.005f;
    const float park=heightMap(h,.89f,0,-1.18f);
    const float move=speed>=0 ? heightMap(h,0,0,-2.66f) : heightMap(h,.89f,1.18f,0);
    const float dynamic=driveRoll(0,speed,0,0,h*.001f)+(move-park)*smooth01(fabsf(speed)/.35f);
    const float weight=(1-smooth01((fabsf(leanDeg)/12.f-.10f)/.90f))*
                       (1-smooth01(fabsf(yaw)/.6f));
    // Do not retain a static height bias during large commanded lean or yaw.
    const float goal=fminf(8.f,fmaxf(-8.f,weight*(park+dynamic)));
    leg=approach(leg,goal,dt,.120f,12.f);
    const float voltage=pivotTrim(0,yaw)*(1-smooth01(fabsf(speed)/.12f));
    pivot=approach(pivot,voltage,dt,.04f,12.f);
    // HeadingHold resets its reference on a turn. Fade the last correction
    // instead of multiplying an already zeroed hold voltage by a weight.
    if(yaw!=0.f) {
      if(!turning){lastHold=heading;holdWeight=1;}
      turning=true;
      holdWeight=approach(holdWeight,1-smooth01(fabsf(yaw)/.24f),dt,.06f,10.f);
      // Never retain stale voltage indefinitely on a small sustained turn.
      lastHold=approach(lastHold,0,dt,.06f,20.f);
      heading=lastHold*holdWeight;
    } else {
      if(turning){turning=false;holdWeight=0;lastHold=heading;}
      holdWeight=approach(holdWeight,1,dt,.06f,10.f);
      if(holdWeight>.999f)holdWeight=1;
      heading=lastHold*(1-holdWeight)+hold*holdWeight;
      if(holdWeight==1)lastHold=hold;
    }
  }
  float roll(float actor)const{return fminf(12.f,fmaxf(-12.f,actor+leg));}
};
}
