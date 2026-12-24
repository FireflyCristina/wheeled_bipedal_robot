#include <cstdio>
#include "assist_107.h"
#include <io.h>
#include <fcntl.h>
// Open-loop only: retain recorded raw actions, including their history.
int main(){
  _setmode(_fileno(stdin),_O_BINARY);
  _setmode(_fileno(stdout),_O_BINARY);
  p104::Damping107 damp;
  p104::Control net;
  p104::Sample s{};
  float x[5]; uint32_t now=0;
  while(fread(x,sizeof(x),1,stdin)==1){
    now+=uint32_t(x[0]); s.p=x[1]; s.gy=x[2];
    net.old[0]=x[3]; net.old[1]=x[4];
    damp.apply(net,s,now,x[0]>=2500 && x[0]<=7500);
    float y[]={damp.strength,net.old[0]*6.5f};
    if(fwrite(y,sizeof(y),1,stdout)!=1) return 1;
  }
  return 0;
}
