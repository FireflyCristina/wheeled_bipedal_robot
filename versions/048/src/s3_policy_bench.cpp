// Offline benchmark. Keep EN low and PCA /OE high.
#include <Arduino.h>
#include "v8_config.h"
#include "s3_actor.h"

static s3actor::Controller nn;
static volatile float checksum;
void setup() {
  for(auto p:v8::wheels) { pinMode(p.enable,OUTPUT); digitalWrite(p.enable,LOW); }
  pinMode(v8::pcaOe,OUTPUT);
  digitalWrite(v8::pcaOe,HIGH);
  Serial.begin(115200);
}

void loop() {
  float y[4],error=0;
  bool ok=s3actor::infer(s3weights::probe,y);
  if(ok) for(int i=0;i<4;i++) error=fmaxf(error,fabsf(y[i]-s3weights::expected[i]));
  if(!ok || error>1e-4f) {
    Serial.println("FAIL policy self-test");
    delay(1000);
    return;
  }
  nn.reset();
  s3actor::Sample s{};
  s.heightLeft=s.heightRight=.1f;
  s3actor::Output out{};
  uint32_t sum=0,peak=0,over=0;
  for(int i=0;i<1000;i++) {
    int ch[4]={1300,600,900+(i%500),1250};
    s.pitch=.001f*((i%120)-60);
    const uint32_t start=micros();
    ok=s3actor::targets(ch,s) && nn.step(s,out);
    const uint32_t us=micros()-start;
    if(!ok) break;
    sum+=us;
    if(us>peak) peak=us;
    over+=us>=s3actor::periodUs;
    checksum+=out.rightV+out.leftV+out.heightMm+out.rollDeg;
    delay(1);
  }
  Serial.printf("NN ok=%d cpu_MHz=%u mean_us=%.2f max_us=%u over_5ms=%u state_B=%u error=%.8f\n",
    ok,getCpuFrequencyMhz(),sum*.001f,peak,over,unsigned(sizeof(nn)),error);
  delay(1000);
}
