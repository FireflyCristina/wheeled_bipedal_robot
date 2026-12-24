#include "../../src/s3_actor.h"
#include "../../src/held_speed.h"
#include "../../src/adaptive_balance.h"
#include <initializer_list>
#include <cassert>
#include <cstdio>

int main(){
  for(int endpoint : {184,1780,240,1760,241,1759,600,1400}) {
    HeldSpeed speed;
    ride::StickRamp ramp;
    const int sign = endpoint<1000?1:-1;
    const bool full = endpoint<=240 || endpoint>=1760;
    float previous=0;
    for(int i=0;i<480;i++){
      int ch[]={1000,i<400?endpoint:1000,1000,1000}, smooth[4];
      ramp.advance(ch,.005f,smooth);
      s3actor::Sample s{};
      assert(s3actor::targets(smooth,s));
      float v=speed.update(ch[1],s.speedTarget,0xfff00000u+5000u*i);
      assert(fabsf(v-previous)<.014f && fabsf(v)<=.500001f);
      if(!full || i<=200 || i>=455) assert(v==s.speedTarget);
      if(full && i>=200 && i<400) {
        float blend=fminf(1.f,(i-200)/150.f);
        assert(fabsf(v-(s.speedTarget+blend*(sign*.5f-s.speedTarget)))<.00001f);
      }
      previous=v;
    }
  }
  HeldSpeed h;
  for(int i=0;i<1200;i++){
    int raw=i<180?200:i<181?1000:i<600?200:1800;
    float v=h.update(raw,raw==200?.35f:raw==1800?-.35f:0,5000*i);
    if(i==380) assert(v==.35f);
    if(i==590) assert(fabsf(v-.5f)<1e-6f);
    if(i==600 || i==800) assert(v==-.35f);
    if(i==1000) assert(fabsf(v+.5f)<1e-6f);
  }
  puts("speed tests passed");
}
extern "C" __declspec(dllexport) void curve(int n,int* raw,float* base,float* fast) {
  HeldSpeed h;
  for(int i=0;i<n;++i) fast[i]=h.update(raw[i],base[i],i*5000u);
}
