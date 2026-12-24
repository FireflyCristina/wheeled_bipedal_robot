#include <cassert>
#include "../../src/balance.h"
#include "../../src/v8_legs.h"
// Linearized rolling inverted pendulum. Positive theta is nose-down.
// Parameter sweep is a sign and regression check, not an identified plant.
static void catchLean(float mass,float height,float theta,float emf) {
  balance::Controller c;
  c.step(.004f,0,0,0,-2.3f,0);
  assert(c.drive>1.65f && c.drive<1.8f);
  c.step(.004f,0,0,0,2.3f,0);
  assert(c.drive< -1.65f && c.drive> -1.8f);
  c.step(.004f,0,0,0,0,0);
  assert(c.drive==0);
  const float r=.0315f, dt=.004f, total=mass+.28f, mh=mass*height;
  const float inertia=mass*(height*height+.06f*.06f), det=total*inertia-mh*mh;
  float velocity=0, omega=0, volts=0;
  for(int i=0;i<1500;i++) {
    const float wheel=velocity/r;
    c.step(dt,0,0,wheel,-theta*57.29578f,-omega*57.29578f);
    const float force=1.55f*(volts-emf*wheel);
    const float moment=mh*9.81f*theta-r*force;
    velocity+=dt*(inertia*force-mh*moment)/det;
    omega+=dt*(total*moment-mh*force)/det;
    theta+=dt*omega;
    volts=c.drive; // one control interval delay
    assert(fabsf(theta)<.15f && fabsf(wheel)<15);
  }
  assert(fabsf(theta)<.01f && fabsf(velocity)<.025f);
}
int main(){
  balance::Controller standBias;
  for(int i=0;i<300;i++)
    standBias.step(.004f,0,0,-1.f,0,0,0,0,5,balance::Mode::Ride,0,1,true);
  assert(standBias.trim<-.2f && standBias.trim>-.3f && standBias.tilt<standBias.trim);
  const float learned = standBias.trim;
  for(int i=0;i<300;i++)
    standBias.step(.004f,0,0,1.f,0,0,0,0,5,balance::Mode::Ride,0,1,true,false);
  assert(standBias.trim==learned);
  balance::Controller baseGain, raisedGain;
  baseGain.step(.004f,0,0,0,-2.f,0,0,0,5,balance::Mode::Ride);
  raisedGain.step(.004f,0,0,0,-2.f,0,0,0,5,balance::Mode::Ride,0,1.25f);
  assert(fabsf(baseGain.drive-2.27118f)<.001f);
  assert(fabsf(raisedGain.drive-2.6625f)<.001f);
  const float predicted = balance::predictedPitch(-1.f,-100.f,.006f);
  assert(fabsf(predicted+1.6f)<.001f);
  assert(balance::predictedPitch(0.f,500.f,.006f)==1.5f);
  assert(balance::predictedPitch(-1.f,-100.f,0.f)==-1.f);
  assert(balance::recoveryStart(-15.f) && !balance::recoveryStart(-17.f));
  assert(balance::recoveryTravel(-15.f) && !balance::recoveryTravel(-21.f));
  balance::Controller recovery;
  recovery.step(.004f,0,0,0,-15.f,0,0,0,5,balance::Mode::Recovery);
  assert(recovery.drive==6.5f);
  for(int sign=-1;sign<=1;sign+=2) {
    assert(balance::trialUpright(sign*5.99f));
    assert(!balance::trialUpright(sign*6.f));
    assert(!balance::trialUpright(sign*59.f));
    balance::Controller start;
    start.step(.004f,0,0,0,sign*4.5f,0);
    assert(-sign*start.drive>2.5f && fabsf(start.drive)<=v8::maxWheelVolts);
    start.step(.004f,0,0,0,sign*4.5f,0,0,0,5,balance::Mode::Boost);
    assert(-sign*start.drive>3.8f && fabsf(start.drive)<4.5f);
    start.step(.004f,0,0,0,sign*10.f,0,0,0,5,balance::Mode::Boost);
    assert(-sign*start.drive==4.5f);
    start.step(.004f,0,1,0,sign*12.f,0,0,0,5,balance::Mode::Ride);
    assert(-sign*start.drive==6.5f && start.turn==0);
    balance::LowSpeedLimit lim;
    for(int i=0;i<120;i++) assert(lim.apply(.004f,sign*6.5f,0)==sign*6.5f);
    for(int i=0;i<60;i++) lim.apply(.004f,sign*6.5f,0);
    assert(fabsf(lim.apply(.004f,sign*6.5f,0)-sign*3.f)<.001f);
    for(int i=0;i<710;i++) lim.apply(.004f,0,3);
    assert(lim.apply(.004f,sign*6.5f,3)==sign*6.5f);
    start.step(.004f,0,0,0,sign*10.f,0);
    assert(-sign*start.drive==v8::maxWheelVolts);
  }
  for(int i=0;i<32;i++) {
    const float lean = i&16 ? 4.5f*DEG_TO_RAD : .04f;
    catchLean(i&1 ? .48f : 1.1f,i&2 ? .09f : .14f,i&4 ? lean : -lean,i&8 ? .09f : .125f);
  }
  balance::Controller drift;
  for(int i=0;i<4000;i++) drift.step(.004f,0,0,2,0,0);
  assert(drift.trim==1);
  for(int i=0;i<4000;i++) drift.step(.004f,0,0,-2,10,30);
  assert(drift.trim==1);
  assert(balance::rollStick(1.f)==-1.f && balance::rollStick(-1.f)==1.f);
  balance::Gate g;
  for(int i=0;i<100;i++) assert(!g.frame(1800,true));
  for(int i=0;i<49;i++) assert(!g.frame(200,true));
  assert(!g.ready);
  assert(!g.frame(200,true) && g.ready);
  for(int i=0;i<10;i++) assert(!g.frame(1000,true));
  for(int i=0;i<4;i++) assert(!g.frame(1800,true));
  assert(g.frame(1800,true));
  assert(!g.frame(1800,true));
  for(int i=0;i<55;i++) g.frame(200,true);
  assert(!g.frame(1800,false));
  for(int i=0;i<10;i++) assert(!g.frame(1800,true));
  for(int i=0;i<55;i++) g.frame(200,true);
  for(int i=0;i<80;i++) g.frame(1000,true);
  assert(!g.ready);
  balance::Controller c;
  c.step(.004f,0,0,0,-5,-20);
  assert(c.drive>0);
  c.step(.004f,0,0,0,5,20);
  assert(c.drive<0);
  for(int i=0;i<400;i++){
    c.step(.004f,1,1,0,i<200?24:0,0);
    assert(fabsf(c.drive)+fabsf(c.turn)<=v8::maxWheelVolts+.0001f);
  }
  assert(c.target==5 && c.tilt<0 && c.turn>0);
  for(int i=0;i<400;i++) c.step(.004f,-1,0,0,0,0);
  assert(c.target==-5 && c.tilt>0 && c.turn==0);
  // A chassis at -6 degrees pitch, rolled by 10 degrees.
  const float r = 10*DEG_TO_RAD, p = -6*DEG_TO_RAD;
  auto s = balance::pitchSample(sinf(p),cosf(p)*sinf(r),cosf(p)*cosf(r),
                                20*cosf(r)+30*sinf(r),-20*sinf(r)+30*cosf(r));
  assert(fabsf(s.angle+6)<0.001f && fabsf(s.rate+20)<0.001f);
  c = {};
  for(int i=0;i<300;i++) c.step(.004f,1,0,0,0,0);
  assert(c.tilt<0);
  for(int i=0;i<300;i++) c.step(.004f,1,0,5,0,0);
  assert(fabsf(c.tilt)<.001f);
  c.step(.004f,0,0,5,0,0);
  assert(c.tilt>0);
  for (int limit=5;limit<=15;limit+=5) {
    c = {};
    for (int i=0;i<600;i++) {
      const float old=c.target;
      c.step(.004f,1,0,0,0,0,0,0,limit);
      assert(c.target-old<=.03201f && c.tilt>=-4.f);
    }
    assert(c.target==limit);
    for (int i=0;i<1200;i++) c.step(.004f,-1,0,0,0,0,0,0,limit);
    assert(c.target==-limit && c.tilt>0 && c.tilt<=4.f);
  }
  for(int lift=-1;lift<=1;lift++) for(int lean=-1;lean<=1;lean++) {
    c = {};
    LegMotion legs;
    uint16_t pulses[4];
    for(int i=0;i<600;i++){
      c.step(.004f,1,1,1,-2,0,lift,lean);
      if(i%5==0) assert(legs.advance(c.height,c.roll,pulses));
    }
    assert((legs.left.position-legs.right.position)*lean > 0 || lean==0);
    assert(c.turn>0 && c.tilt<0);
    const float height=c.height,roll=c.roll;
    c.step(.004f,-1,-1,0,20,40,-lift,-lean);
    assert(c.height==height && c.roll==roll && c.turn==0);
    assert(c.drive==-v8::maxWheelVolts);
  }
}
