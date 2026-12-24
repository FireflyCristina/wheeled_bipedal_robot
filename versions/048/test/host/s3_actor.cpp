#include "../../src/s3_actor.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <limits>
int main(int argc,char** argv) {
  using namespace s3actor;
  std::ifstream in(argc>1?argv[1]:"sim/runs/adaptive_s3/replay.txt");
  Controller model;
  Output out;
  Sample s{};
  float peak=0;
  int rows=0;
  while(in >> s.pitch >> s.pitchRate >> s.roll >> s.rollRate >> s.yawRate >> s.right >> s.left
           >> s.heightLeft >> s.heightRight >> s.travel) {
    int ch[4];
    for(int& k:ch) in >> k;
    assert(targets(ch,s));
    float targets[4];
    for(float& t:targets) assert(in >> t);
#ifdef S3_HEADING_PROFILE
    float steering;
    assert(in >> s.trimRad >> steering);
    s.dt=.005f;
#endif
    assert(model.step(s,out));
    for(int j=0;j<4;j++) peak=fmaxf(peak,fabsf(model.last[j]-targets[j]));
#ifdef S3_HEADING_PROFILE
    peak=fmaxf(peak,fabsf(model.steering-steering));
#endif
    assert(fabsf(out.rightV)<=6.50001f && fabsf(out.leftV)<=6.50001f);
    assert(out.heightMm>=85 && out.heightMm<=135 && fabsf(out.rollDeg)<=v8::legRollMaxDeg);
    ++rows;
  }
  printf("frames=%d max_abs_error=%.9g state=%zu bytes\n",rows,peak,sizeof(model));
  assert(rows==2000 && peak<1e-4f);
  int ch[]={1800,200,1800,200};
  assert(targets(ch,s) && s.speedTarget>0 && s.yawTarget>0 && s.rollTarget>0 && s.heightTarget<.135f);
  ch[2]=40;
  assert(!targets(ch,s));
  s.pitch=std::numeric_limits<float>::quiet_NaN();
  assert(!model.step(s,out) && !model.ready && out.leftV==0 && out.rightV==0);
}
