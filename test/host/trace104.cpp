// Exercise the actual packet packer and sender with one-slot host queues.
#include <cstdint>
#include <cstdio>
#include <cassert>
#include <cstring>
#include "policy_104.h"
struct Queue {
  unsigned size;
  unsigned char item[1100];
  bool full;
};
using QueueHandle_t=Queue*;
#define pdMS_TO_TICKS(x) (x)
#define pdTRUE 1
#define pdPASS 1
Queue* xQueueCreate(int,unsigned n){return new Queue{n,{},false};}
int xTaskCreatePinnedToCore(void(*)(void*),const char*,int,void*,int,void*,int){return 1;}
int xQueueSend(Queue* q,const void* p,int wait){
  assert(wait==0);
  if(q->full)return 0;
  memcpy(q->item,p,q->size); q->full=true;return 1;
}
int xQueueReceive(Queue* q,void* p,int wait){
  if(!q->full){if(wait) throw 1; return 0;}
  memcpy(p,q->item,q->size); q->full=false;return 1;
}
struct {void write(const uint8_t* data,unsigned n){fwrite(data,1,n,stdout);}}Serial;
struct Feedback{ bool primaryMissing;
  struct {uint32_t timestamp;float ax,ay,az,gx,gy,gz;} imu[2];
  struct {uint32_t encoderAt,errors,tracedSample,tracedAt; float lastQ;} wheel[2];
  uint32_t primaryReadUs,primarySamples,held,primaryMissed,imuErrors[2],legWrites,legFailures;
  float legLeftMm,legRightMm;
};
struct Command{bool armed;};
bool rcValid=true;
#include "trace_104.h"
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(){
#ifdef _WIN32
  _setmode(_fileno(stdout),_O_BINARY);
#endif
  trace104::init();
  p104::Sample s{.1f,.02f,.3f,.4f,.5f,3.f,4.f};
  p104::Control net;
  Command c{true};
  Feedback f{};
  f.imu[1].gy=19; f.legLeftMm=111; f.wheel[1].lastQ=-3;
  int ch[]={1001,1012,1510,1000,1800};
  for(uint32_t i=1;i<=6;++i){
    uint32_t us=0xffffe000u+5000*i;
    f.primarySamples=i;
    f.imu[1].timestamp=us;
    f.wheel[1].tracedSample=f.wheel[0].tracedSample=us-5000;
    f.wheel[1].tracedAt=us-4000;
    f.wheel[0].tracedAt=us-3000;
    assert(net.step(s,{0,0,.1f,0}));
    assert(net.phase==i%4);
    const unsigned lags[]={0,1,2,4,10,20};
    for(int k=0;k<6;k++){
#ifdef FIXED_PHASE_104
      assert(net.input[28*k+27]==.5f);
#else
      assert(net.input[28*k+27]==(i>lags[k]?(i-1-lags[k])%4:0)/3.f);
#endif
    }
    trace104::push(f,c,net,s,ch,true,true,true,1,i,us+50,us+100,us+700,us+710,0);
    if(i==3) continue;
    trace104::text("ok\n",3);
    try{trace104::writer(nullptr);}catch(int){}
  }
}

