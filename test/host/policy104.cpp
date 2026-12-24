#include "policy_104.h"
#include <cstdio>
#include <cassert>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
int main(){
#ifdef _WIN32
  _setmode(_fileno(stdin),_O_BINARY);
  _setmode(_fileno(stdout),_O_BINARY);
#endif
  static p104::Control net;
  static p104::Attitude att;
  static p104::Encoder enc[2];
  assert(net.actor.test());
  float in[13];
  while(fread(in,sizeof(float),13,stdin)==13){
    if(in[0]){net.reset(); att.valid=false;}
    p104::Sample s{};
    assert(att.update(in+1,in+4,0,0,.005f,s));
    s.left=enc[1].sample(in[7],-1,net.first,.005f);
    s.right=enc[0].sample(in[8],1,net.first,.005f);
    assert(net.step(s,{in[9],in[10],in[11],in[12]}));
    float out[]={net.leftV,net.rightV,net.hL,net.hR};
    fwrite(net.input,sizeof(float),168,stdout);
    fwrite(net.old,sizeof(float),6,stdout);
    fwrite(out,sizeof(float),4,stdout);
  }
}
