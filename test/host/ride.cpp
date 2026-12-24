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
#include "s3_actor.h"
#include "balance.h"
#include "v8_legs.h"
using std::max;
using std::min;
struct Sample {float ax,ay,az,gx,gy,gz; uint32_t timestamp;};
struct Wheel {float rawDeg=0,speed=0,lastQ=0,peakQ=0; int direction=1; unsigned errors=0,appliedSamples=0;};
struct Feedback {
  Sample imu[3]{};
  Wheel wheel[2];
  bool pcaReady=true,wheelsAligned=true,primaryMissing=false;
  float legLeftMm=100,legRightMm=100;
  uint32_t primaryReadUs=500,imuErrors[3]{},legWrites=0,held=0,legFailures=0;
  int imu3Id=-1;
} f;
struct Command {
  bool armed=false,legs=false;
  uint32_t generation=0,voltageAt=0,sampleAt=0,updatedAt=0,imuReadUs=0;
  float trim[4]{},height=0,roll=0,volts[2]{};
  balance::Mode mode=balance::Mode::Trial;
} command;
uint32_t ticks=0,shadowStart=0,motionTimeoutUs=12000;
uint32_t micros(){return ticks;}
static bool fault=false,rcValid=true,serviceReady=true,encoderOk=true;
bool encodersFresh(const Feedback&,uint32_t){return encoderOk;}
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
#include "s3_ride.inc"
void frame(int sw,bool expect,bool sample=true) {
  ticks+=shadowCalibrated?5000:4000;
  channels[4]=sw;
  if(sample) f.imu[1].timestamp=ticks;
  rideLoop();
  if(command.armed!=expect) fprintf(stderr,"us=%u CH5=%d expected=%d reason=%s saves=%d\n",ticks,sw,expect,stopReason,saves);
  assert(command.armed==expect && command.legs==expect);
  if(expect) {
    for(auto v: command.volts) assert(isfinite(v) && fabsf(v)<=6.5f);
    uint16_t pulses[4]; assert(legPulses(command.height,command.roll,pulses));
  }
}
int main(){
  ride::Calibration highScale;
  Sample stationary{.182f,-.001f,1.053f,1.42f,-.45f,-1.f,0};
  for(unsigned i=1;i<=501;++i) {
    stationary.timestamp=i*4000;
    stationary.az=(i%2)?1.058f:1.047f;
    highScale.add(stationary);
  }
  assert(highScale.done && fabsf(highScale.gravity-1.068f)<.001f);
  assert(!highScale.dynamicAcceleration(1.155f));
  assert(highScale.dynamicAcceleration(1.45f));
  ride::Calibration rejected;
  stationary.az=1.3f;
  rejected.add(stationary);
  assert(!rejected.n && !strcmp(rejected.lastReset,"gravity"));
  stationary.az=1.05f;
  stationary.gx=15;
  rejected.add(stationary);
  assert(!rejected.n && !strcmp(rejected.lastReset,"rate"));
  ride::WriteRecovery recovery;
  const uint32_t start=UINT32_MAX-50000;
  recovery.failed(start);
  recovery.failed(start+90000);
  assert(!recovery.expired(start+99999) && recovery.expired(start+100000));
  recovery={};
  assert(!recovery.expired(start+200000));
  assert(ride::commonAssist(0)==0 && ride::commonAssist(1)==.45f);
  assert(ride::commonAssist(-6.5f)==-.85f && ride::commonAssist(6.5f)==.85f);
  ride::StickRamp ramp;
  const int sticks[]={1800,200,1800,200};
  int filtered[4];
  ramp.advance(sticks,.005f,filtered);
  assert(filtered[0]==1016 && filtered[1]==984);
  for(int i=1;i<50;i++) ramp.advance(sticks,.005f,filtered);
  for(int i=0;i<4;i++) assert(filtered[i]==sticks[i]);
  ride::StickRamp pivot;
  const int center[4]={1000,1000,1000,1000};
  pivot.value[0]=1800;
  pivot.advance(center,.005f,filtered,true);
  assert(filtered[0]==1768);
  pivot.value[1]=1500;
  pivot.advance(center,.005f,filtered,true);
  assert(filtered[0]==1752);
  ride::BalancePoint helper;
  assert(helper.recovery(-12,0,0,0)>2);
  assert(helper.recovery(12,0,0,0)<-2);
  helper.update(.005f,true,0,0,0,0,0);
  for(int i=0;i<200;i++) helper.update(.005f,true,-.03f,0,0,0,0);
  assert(helper.trim<0 && helper.trim>-.5f);
  auto trim=helper.trim;
  for(int i=0;i<200;i++) helper.update(.005f,false,.1f,0,0,0,0);
  assert(trim==helper.trim);
  for(int i=0;i<200;i++) helper.update(.005f,true,.1f,0,0,0,0);
  assert(trim==helper.trim);
  f.imu[1]={.108f,0,.994f,-3.5f,.24f,1.35f,0};
  for(int i=0;i<600;i++)frame(1800,false);
  assert(shadowCalibrated);
  Serial.input="level\n";
  frame(1800,false);
  assert(!saves);
  Serial.input="level\r\n";
  for(int i=0;i<510;i++)frame(200,false);
  assert(saves==1 && fabsf(saved.pitch-.108f)<.001f);
  ride::Calibration tilted;
  Sample sample{-.4f,0,.9165f,1.f,2.f,3.f,0};
  for(int i=1;i<=510;i++){
    sample.timestamp=i*5000;
    tilted.add(sample,&saved);
  }
  assert(tilted.done && tilted.pitch==saved.pitch && tilted.rate[1]==2.f);
  Serial.input="level\n";
  frame(200,false);frame(1800,false);
  ticks+=20000; // New static window after repositioning the chassis.
  f.imu[1].ax=-.62f; f.imu[1].az=.785f;
  for(int i=0;i<550;i++)frame(200,false);
  frame(1800,false);
  assert(saves==1);
  f.imu[1].ax=.108f; f.imu[1].az=.994f;
  ticks+=20000;
  frame(200,false); frame(1000,false); frame(1800,true);
  for(int i=0;i<3000;i++){
    for(int k=0;k<4;k++)channels[k]=1000+int(790*sin(.01*i+k));
    frame(1800,true);
  }
  const Command last=command;
  for(int i=0;i<19;i++) {
    frame(1800,true,false);
    assert(command.updatedAt==last.updatedAt && command.volts[0]==last.volts[0] &&
           command.volts[1]==last.volts[1]);
  }
  frame(1800,true);
  assert(command.updatedAt!=last.updatedAt);
  for(int i=0;i<19;i++) frame(1800,true,false);
  frame(1800,false,false);
  assert(!strcmp(stopReason,"imu"));
  frame(1800,false);
  frame(200,false);frame(1800,true);
  frame(1000,false,false); frame(1800,false);
  frame(200,false);frame(1800,true);
  rcValid=false;frame(1800,false);rcValid=true;frame(1800,false);
  frame(200,false);frame(1800,true);fault=true;frame(1800,false);
  fault=false;frame(1800,false);frame(200,false);frame(1800,true);
  encoderOk=false;frame(1800,false);
  encoderOk=true;frame(200,false);frame(1800,true);
  f.imu[1].gy=200;
  for(int i=0;i<32;i++)frame(1800,true);
  for(int i=0;i<16 && command.armed;i++) {
    ticks+=5000; f.imu[1].timestamp=ticks; rideLoop();
  }
  assert(!command.armed && !strcmp(stopReason,"pitch_fall"));
  puts("PASS startup, 15s mixed controls, missing frame, CH5, RF, driver, encoder");
}
