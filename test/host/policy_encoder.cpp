#include <cassert>
#include <cmath>
#include "policy_encoder.h"

int main() {
  PolicyEncoder state;
  uint32_t now=0xfffff000u;
  int count=4094;
  double a=0,b=0;
  assert(state.update(count*360.f/4096.f,now)==0);
  for(int i=0;i<3000;i++){
    int delta=i%11-5;
    int us=500+(i%5)*100;
    now+=us;
    count=(count+delta+4096)%4096;
    double dt=us*1.e-6;
    a+=(delta*(6.283185307179586/4096.)-dt*a)/(.0025+dt);
    b+=dt*(a-b)/(.0025+dt);
    float y=state.update(count*360.f/4096.f,now);
    assert(std::abs(y-b)<1.e-4);
    assert(state.update(count*360.f/4096.f,now)==y);
  }
  assert(state.update(180.f,now+120000u)==0.f);
}
