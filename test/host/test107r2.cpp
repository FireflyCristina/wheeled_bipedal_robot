#include <cassert>
#include <cstdio>
#include <initializer_list>
#include "assist_107r2.h"
using namespace p104;
int main(){
  const int centers[]={985,1024,1000,1014};
  const int lo[]={184,200,200,200},hi[]={1784,1800,1800,1800};
  for(int ch=0;ch<4;ch++){
    int rc[]={985,1024,1000,1014};
    float last=-1.f;
    for(int value=64;value<=2020;value++){
      rc[ch]=value;
      Target t{};
      assert(targets(rc,t));
      const float axes[]={-t.w/1.2f,-t.u/.5f,(t.h-.1f)/(t.h<.1f?.015f:.035f),-t.lean/(12*rad)};
      float x=axes[ch];
      assert(x>=last-1.e-6f && fabsf(x)<1.00001f);
      assert((x==0)==(abs(value-centers[ch])<=35));
      if(value<=lo[ch])assert(fabsf(x+1)<1.e-5f);
      if(value>=hi[ch])assert(fabsf(x-1)<1.e-5f);
      last=x;
    }
  }
  for(int d:{-1,1}){
    BoostR2 b;
    int endpoint=d>0?280:1720;
    uint32_t start=0xfff00000;
    for(unsigned i=0;i<400;++i){
      float u=b.update(endpoint,.45f*d,start+i*5000,true);
      float want=.45f+.30f*fminf(1.f,fmaxf(0.f,(float(i)-120.f)/120.f));
      assert(fabsf(u*d-want)<1.e-5f);
    }
    assert(b.update(endpoint+d,.45f*d,start+2000000,true)==.45f*d);
    assert(b.update(endpoint,.45f*d,start+2010000,true)==.45f*d);
    assert(b.update(endpoint,.45f*d,start+4010000,false)==.45f*d);
    assert(b.update(1000,0,start+4015000,true)==0);
    assert(b.update(2000-endpoint,-d*.45f,start+4020000,true)==-d*.45f);
  }
  for(ModeR2 mode:{Fast,Predict}){
    Control net;
    Sample s{};
    Target t{0,0,.10f,0};
    DampingR2 damp;
    for(int j=0;j<200;++j){
      float wave=sinf(j*6.2831853f/12.f);
      s.gy=.5f*wave;
      net.old[0]=wave*.5f; net.old[1]=.1f;
      net.leftV=6.5f*(net.old[0]+.1f);net.rightV=6.5f*(net.old[0]-.1f);
      damp.apply(net,s,t,0,0xfff80000u+5000u*j,true,mode);
      assert(fabsf((net.leftV-net.rightV)/13-.1f)<1.e-5f);
      if(j>100 && fabsf(wave)>.99f)assert(fabsf(net.old[0])<.47f);
    }
    assert(damp.strength>.99f);
    for(int i=0;i<4;i++){
      DampingR2 copy=damp;
      Sample x=s;
      if(i==1)x.gy=2.1f;
      if(i==2)x.p=.25f;
      net.old[0]=.6f;
      copy.apply(net,x,t,i==0?.4f:0,0xfff80000u+1000000u,i!=3,mode);
      assert(net.old[0]==.6f && copy.strength==0);
    }
    for(int j=200;j<240;j++){
      s.gy=0;net.old[0]=.12f;
      damp.apply(net,s,t,0,0xfff80000u+5000u*j,true,mode);
    }
    assert(damp.strength==0);
  }
  puts("107R2 thresholds, ramp, rollover, selective damping and bypass OK");
}
