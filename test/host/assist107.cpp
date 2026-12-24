#include "assist_107.h"
#include <vector>
using namespace p104;
struct Lane {Control net; SpeedLimit limit; Assist107 assist;};
static std::vector<Lane> lanes;
extern "C" __declspec(dllexport) int tick107(int i,int n,const float* x,float* y){
  if(!i){lanes.clear();lanes.resize(n);}
  for(int j=0;j<n;j++,x+=15,y+=10){
    Lane& l=lanes[j];
    Control& c=l.net;
    Sample s{x[0],x[1],x[2],x[3],x[4],x[5],x[6]};
    Target t{x[7],x[8],x[9],0};
    if(!i){l.assist.reset(0);c.old[2]=(x[10]-.11f)/.025f;}
    c.hL=x[10];c.hR=x[11];
    if(x[12]==0){
      t.u=l.limit.update(t.u);
      if(!c.step(s,t))return 0;
    }else if(!l.assist.step(c,l.limit,s,t,t.u>0?200:t.u<0?1800:1000,
               i*5000,true,true,x[13],x[12]))return 0;
    for(int k=0;k<6;k++)y[k]=c.old[k];
    y[1]=(c.leftV-c.rightV)/13.f;
    y[6]=l.assist.trim.pitch;y[7]=l.assist.trim.yaw;
    y[8]=l.assist.damping.strength;y[9]=l.limit.value;
  }
  return 1;
}
