#include "ride_assist.h"
// Replay the actual embedded policy on MuJoCo observations.
extern "C" void stepRide(int mode,int reset,const float* x,const int* ch,float* result) {
  static s3actor::Controller net;
  static ride::Assist assist;
  if(reset) {net.reset(); assist={};}
  s3actor::Sample s{x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],x[8],x[9]};
  s3actor::Output o;
  if(!s3actor::targets(ch,s)||!net.step(s,o)) abort();
  for(int i=0;i<4;i++) result[i]=net.last[i];
  if(mode) result[0]+=assist.update(s,.005f,mode==2?.012f:mode==3?.024f:0.f,mode>=4?4.5f:3.f,mode)/6.5f;
}
