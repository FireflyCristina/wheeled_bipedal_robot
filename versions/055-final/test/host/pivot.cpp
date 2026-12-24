#include "../../src/pivot_trim.h"
#include <cassert>
extern "C" __declspec(dllexport) float extra(float v,float w){
  return pivotTrim(v,w);
}
int main(){
  assert(fabsf(extra(0,1.2f)-.90f)<1e-5f && fabsf(extra(0,.6f)-1.81f)<1e-5f);
  assert(extra(0,2.f)==.90f && extra(0,-1.2f)==-.65f && extra(0,0)==0);
  assert(extra(0,-.6f)==-.325f && extra(0,-2.f)==-.65f);
  assert(extra(.01f,-1.2f)==0 && extra(-.01f,-1.2f)==0);
  assert(extra(.01f,1.2f)==0 && extra(-.01f,1.2f)==0);
  float prev=0;
  for(int i=0;i<=765;i++){
    float v=extra(0,1.2f*i/765.f);
    assert(v>=0 && v<=1.841f && fabsf(v-prev)<.021f);
    prev=v;
  }
}
