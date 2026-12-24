#include <initializer_list>
#include "wheel_bench.h"
#include <cassert>
int main(){
  using namespace bench;
  for(float phase : {0.01f,3.1f,6.25f}) {
    Fit a,b;
    for(int i=0;i<1000;i++){
      float theta=(i/1000.f-.5f)*tau;
      a.add((phase+theta-.6f)/7,theta,7);
      b.add((phase-theta+.6f)/7,-theta,7);
    }
    float z=0;
    assert(estimate(a,b,7,z) && fabsf(z-phase)<.001f);
    assert(!estimate(b,a,7,z));
    Fit empty;
    assert(!estimate(empty,b,7,z));
  }
  Meter m; Results r;
  for(unsigned i=0;i<3000;i++) assert(m.feed(i*1000+1,tau*5*i*.001f,0,i,r));
  assert(fabsf(r.rpm[0]-300)<.1f);
  assert(!m.feed(3050001,200,0,1500,r));
  Meter stopped;
  assert(stopped.feed(1,0,0,0,r));
  for(unsigned i=1;i<=22;i++) assert(stopped.feed(50000*i+1,0,1,50*i,r));
  assert(!stopped.feed(1150001,0,1,1150,r));
  Meter jitter;
  assert(jitter.feed(1,0,2,0,r));
  assert(jitter.feed(50001,0,2,50,r));
  assert(jitter.feed(100001,1,2,100,r));
  assert(jitter.slowUs==0);
}
