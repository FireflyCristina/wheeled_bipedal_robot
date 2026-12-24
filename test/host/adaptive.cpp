#include "adaptive_balance.h"
#include "heading_hold.h"
#include "ride_coordination.h"
extern "C" int coordinationSize() { return sizeof(ride::Coordination); }
extern "C" void coordinate(ride::Coordination* state,float dt,float target,float yawRate,
    float pitchRate,float roll,float pitch,float drive,float height,float lean,float h,float r,float* out) {
  state->step(dt,target,yawRate,pitchRate,roll,pitch,drive,height,lean,h,r,out);
}
extern "C" int headingSize() { return sizeof(ride::HeadingHold); }
extern "C" float hold(ride::HeadingHold* h,float dt,float distance,float yawRate,
                      float pitchRate,float roll,float pitch,float speed,float turn,float* volts) {
  float error=h->update(dt,distance,yawRate,pitchRate,roll,pitch,speed,turn);
  *volts=h->voltage;
  return error;
}
extern "C" void adapt(ride::BalancePoint* state, int reset, int neutral,
                      float travel,float pitch,float rate,float right,float left,float* out) {
  if (reset) *state={};
  state->update(.005f,neutral,travel,pitch,rate,right,left);
  out[0]=state->trim;
  out[1]=state->recovery(pitch,rate,right,left);
}
extern "C" int stateSize() { return sizeof(ride::BalancePoint); }
