// g++ -std=c++11 -Itest/host -Isrc test/host/legs.cpp -o .pio/legs-test.exe
#include "v8_legs.h"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
  uint16_t p[4];
  assert(servoRangesConfigured());
  assert(!legPulses(84,0,p) && !legPulses(136,0,p));
  assert(!legPulses(100,11,p) && !legPulses(NAN,0,p));
  assert(legPulses(100,0,p));
  const int home[] = {331,274,317,325};
  for(int ch=0;ch<4;++ch) assert(v8::pulseTicks(p[v8::legIndexByChannel[ch]])==home[ch]);
  for(int h=850;h<=1350;++h) for(int r=-10;r<=10;++r) {
    float l,rt;
    assert(legTargets(h/10.f,r,l,rt));
    assert(fabsf(l+rt-h/5.f)<0.001f);
    if(h==850 || h==1350) assert(l==rt);
    for(float t : {-5.f,0.f,5.f}) {
      float trim[4]={t,t,t,t};
      assert(legPulses(h/10.f,r,p,trim));
      for(unsigned i=0;i<4;i++) {
        const auto& c=v8::servoRanges[i];
        assert(p[i]>=c.minPulseUs && p[i]<=c.maxPulseUs);
      }
    }
  }
  LegMotion m;
  std::mt19937 rng(42);
  float height=100,roll=0;
  for(int k=0;k<50000;++k) {
    if(k%17==0) {height=85+(rng()%51); roll=int(rng()%21)-10;}
    auto before=m;
    assert(m.advance(height,roll,p));
    for(int side=0;side<2;side++){
      auto old=side?before.right:before.left;
      auto curr=side?m.right:m.left;
      assert(fabsf(curr.position-old.position)<=1.0001f);
      assert(fabsf(curr.velocity-old.velocity)<=0.0801f);
      assert(fabsf(curr.position-old.position-curr.velocity)<0.0001f);
    }
  }
  for(float h : {85.f,135.f,100.f}) {
    for(int i=0;i<70;i++) assert(m.advance(h,0,p));
    assert(fabsf(m.left.position-h)<.001f && fabsf(m.right.position-h)<.001f);
    printf("%.0f mm:",h);
    for(auto i:v8::legIndexByChannel) printf(" %d",v8::pulseTicks(p[i]));
    puts("");
  }
}
