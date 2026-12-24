// Exercise the firmware loop with timestamped sensor frames and GPIO stubs.
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include "ride_start.h"
#include "adaptive_balance.h"
#include "ride_recovery.h"
#include "policy_104.h"
#ifdef ASSIST_107R2
#include "assist_107r2.h"
#elif defined(ASSIST_107R1)
#include "assist_107.h"
#endif
#include "balance.h"
#include "v8_legs.h"
using std::max;
using std::min;
struct ImuRaw {float ax,ay,az,gx,gy,gz; uint32_t timestamp;};
struct Wheel {float rawDeg=0,speed=0,lastQ=0,peakQ=0; uint32_t encoderAt=0,maxApply=0; int direction=1; };
struct Feedback {
  ImuRaw imu[3]{};
  Wheel wheel[2];
  bool pcaReady=true,wheelsAligned=true,primaryMissing=false;
  float legLeftMm=100,legRightMm=100;
  uint32_t primaryMissed=0,primaryReadUs=500,imuErrors[3]{},legWrites=0,held=0,legFailures=0;
  int imu3Id=-1;
} f;
struct Command {
  uint32_t legFrame104=0; float left104=0,right104=0; bool armed=false,legs=false;
  uint32_t generation=0,voltageAt=0,sampleAt=0,updatedAt=0,imuReadUs=0;
  float trim[4]{},height=0,roll=0,volts[2]{};
  balance::Mode mode=balance::Mode::Trial;
} command;
uint32_t ticks=0,shadowStart=0,motionTimeoutUs=12000;
uint32_t micros(){return ticks;}
static bool fault=false,rcValid=true,serviceReady=true,encoderOk=true;
bool encodersFresh(const Feedback&,uint32_t,bool){return encoderOk;}
Feedback readFeedback(){return f;}
Command readCommand(){return command;}
void receiveControls(){}
int channels[]={1000,1000,1000,1000,1800},padDuty[]={49,50,50,50,50,50};
std::atomic<bool> shadowCalibrated{false};
constexpr auto drivePins=v8::wheels;
float legTrimDeg[4]{},fallAngle=30;
const char* stopReason="boot";
void stopOutputs(const char* s){command.armed=command.legs=false; ++command.generation;stopReason=s;}
int digitalRead(int pin){return pin==drivePins[0].fault?!fault:1;}
struct Periodic {uint32_t next,period; bool due(uint32_t t){
  if(int32_t(t-next)<0)return false;
  next+=period;return true;
}};
struct {
  const char* input="";
  int available(){return *input!=0;}
  int read(){return *input++;}
  int availableForWrite(){return 512;}
  size_t write(const uint8_t*,size_t n){return n;}
} Serial;
ride::Level saved;
int saves=0;
bool rideLevelIO(ride::Level& ref,bool write){
  if(write){saved=ref; ++saves; return true;}
  if(!saves)return false;
  ref=saved;return true;
}
#define portENTER_CRITICAL(x) ((void)0)
#define portEXIT_CRITICAL(x) ((void)0)
#define ulTaskNotifyTake(x,y) ((void)0)
constexpr float armAngle=8;

#include "ride_104.inc"
void frame(int sw,bool expected,bool ack=true){
  ticks+=shadowCalibrated?5000:4000;
  f.imu[1].timestamp=ticks; f.wheel[0].encoderAt=f.wheel[1].encoderAt=ticks;
  channels[4]=sw;
  uint32_t prev=command.legFrame104;
  rideLoop();
#ifdef PREVIEW_104
  expected=false;
#endif
  if(command.armed!=expected) fprintf(stderr,"t=%u sw=%d reason=%s\n",ticks,sw,stopReason);
  assert(command.armed==expected && command.legs==expected);
  if(command.legFrame104!=prev){
    assert(expected);
    uint16_t pulses[4];
    assert(pairPulses(command.left104,command.right104,pulses,command.trim));
    if(ack){++f.legWrites; f.legLeftMm=command.left104; f.legRightMm=command.right104;}
  }
  if(expected) for(float v:command.volts) assert(isfinite(v)&&fabsf(v)<=6.5f);
}
int main(){
  f.imu[1].az=1;
  for(int i=0;i<530;i++) frame(1800,false);
  assert(shadowCalibrated);
  frame(200,false);channels[1]=200;frame(1800,true);
  channels[1]=1000;frame(1000,false); f.legWrites=0;
  frame(200,false);frame(1800,true);
#ifndef PREVIEW_104
  p104::Control independent;
  p104::SpeedLimit reference;
  p104::Sample imu{};
  auto compare=[&](){
    p104::Target target;
    assert(p104::targets(channels,target));
    target.u=reference.update(target.u);
    assert(independent.step(imu,target));
    assert(fabsf(command.volts[0]-independent.rightV)<1e-5f);
    assert(fabsf(command.volts[1]+independent.leftV)<1e-5f);
    assert(fabsf(command.left104-1000*independent.hL)<1e-4f);
    assert(fabsf(command.right104-1000*independent.hR)<1e-4f);
  };
  compare();
#endif
  for(int i=0;i<79;i++){
    for(int j=0;j<4;j++) channels[j]=200+1600*((i>>j)&1);
    frame(1800,true);
#ifndef PREVIEW_104
    compare();
#endif
  }
#ifndef PREVIEW_104
  assert(f.legWrites==20);
#endif
  frame(1000,false);
  for(int i=0;i<4;i++) channels[i]=1000;
  for(bool* flag:{&rcValid,&serviceReady,&encoderOk,&f.pcaReady,&f.wheelsAligned}){
    frame(200,false);frame(1800,true);
    *flag=false;frame(1800,false);*flag=true;frame(1800,false);
  }
  frame(200,false);frame(1800,true);fault=true;frame(1800,false);fault=false;
  frame(200,false);frame(1800,true,false);frame(1800,true,false);
  for(int j=0;j<320;j++) frame(1800,true,j%8!=3);
  frame(1000,false);
  frame(200,false);frame(1800,true);ticks+=5000;frame(1800,true);
  ticks+=15000;rideLoop();
#ifndef PREVIEW_104
  assert(command.armed);
#endif
  ticks+=85000;rideLoop();assert(!command.armed);
  ride::WriteRecovery wr;
  wr.failed(0xfffffff0u);wr.failed(5000);
  assert(!wr.expired(99983) && wr.expired(99984));
  assert(!ride::focExpired(19999,0) && ride::focExpired(20000,0));
  frame(200,false);frame(1800,true);
  f.wheel[0].speed=100;frame(1800,false);f.wheel[0].speed=0;
  Serial.input="level\n"; for(int i=0;i<520;i++) frame(200,false);
  assert(saves==1);
  p104::Target t{};
  int ch[]={1800,200,1000,1800};
  assert(p104::targets(ch,t) && t.u==.5f && t.w==-1.2f && t.lean<0);
  ch[3]=1904; assert(p104::targets(ch,t) && t.lean<0);
  ch[2]=40; assert(!p104::targets(ch,t));
  p104::Encoder e;
  assert(e.sample(359,1,true,.005f)==0);
  assert(fabsf(e.sample(1,1,false,.005f)-.65f*2*p104::rad/.005f)<.0001f);
  p104::Attitude a;
  p104::Sample s{};
  float g[]={0,0,0},acc[]={.1f,0,.9949874f};
  assert(a.update(acc,g,asinf(.1f),0,.005f,s)&&fabsf(s.p)<1e-6f);
  p104::Control symmetry;
  float input[168]={},mirror[168]={},y[6],my[6];
  int odd[]={2,3,4,8,11,13,15,17,22,23,26};
  for(int k=0;k<168;k+=28){
    for(int j=0;j<28;j++) if(j<18||j>21) input[k+j]=mirror[k+j]=sinf(k+j*.52f);
    for(int j:odd) mirror[k+j]=-input[k+j];
    std::swap(mirror[k+5],mirror[k+6]);
  }
  assert(symmetry.actor.infer(input,y) && symmetry.actor.infer(mirror,my));
  for(int j=0;j<6;j++) assert(fabsf(y[j]-(j%2?-my[j]:my[j]))<1e-6f);
  input[18]=.001f;assert(!symmetry.actor.infer(input,y));
  input[18]=0;input[0]=NAN;assert(!symmetry.actor.infer(input,y));
  for(float sign:{1.f,-1.f}){
    p104::SpeedLimit limiter;
    assert(limiter.update(.3f*sign)==.3f*sign);
    assert(limiter.update(0)==0);
#ifdef MODEL_106
    assert(fabsf(limiter.update(.5f*sign)-.0075f*sign)<1.e-6f);
    for(int i=1;i<67;i++) limiter.update(.5f*sign);
    assert(limiter.value==.5f*sign && !limiter.active);
#else
    assert(limiter.update(.5f*sign)==.5f*sign);
#endif
    for(int i=0;i<134;i++){
      float v=limiter.value;
      assert(fabsf(limiter.update(-.5f*sign)-v)<=.007501f);
    }
    assert(limiter.value==-.5f*sign && !limiter.active);
    for(int i=0;i<67;i++) limiter.update(0);
    assert(limiter.value==0 && !limiter.active);
    limiter.update(.5f*sign);
#ifdef MODEL_106
    for(int i=1;i<67;i++) limiter.update(.5f*sign);
#endif
    for(int i=1;i<=20;i++) limiter.update((.5f-.05f*i)*sign);
    assert(limiter.value*sign>.34f && limiter.active);
  }
  puts("ride104 OK");
}
