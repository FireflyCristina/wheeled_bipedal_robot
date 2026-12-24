#pragma once
#include "assist_107.h"

namespace p104 {
enum ModeR2 { Off, Original, Fast, Predict };
constexpr ModeR2 selectedR2=Predict;
struct BoostR2 {
  int dir=0;
  uint32_t since=0;
  float update(int ch,float normal,uint32_t now,bool continuous){
    int d=ch<=280?1:ch>=1720?-1:0;
    if(!continuous || dir!=d || !d){dir=d;since=now;}
    if(!d || d*normal<=0)return bound(normal,.5f);
    uint32_t held=now-since;
    constexpr uint32_t waitUs=600000u,rampUs=600000u;
    if(held<=waitUs)return bound(normal,.5f);
    if(held>=waitUs+rampUs){
      since=now-(waitUs+rampUs);
      return .75f*d;
    }
    return normal+(.75f*d-normal)*float(held-waitUs)/rampUs;
  }
};

struct DampingR2 {
  Damping107 original;
  float slow=0,strength=0,prevU=0,prevW=0,prevH=.1f,prevLean=0;
  float history[32]={},rates[32]={};
  unsigned head=0,valid=0,edges=0,guard=0;
  uint32_t edge[7]={};
  int sign=0;
  float raw=0;
  void clear(float u){
    strength=0;edges=valid=0;sign=0;slow=u;
  }
  float delayed(const float *buffer,float lag)const {
    unsigned i=unsigned(lag);
    return buffer[(head-i)&31]*(1-(lag-i))+buffer[(head-i-1)&31]*(lag-i);
  }
  void apply(Control& net,const Sample& s,const Target& t,float request,
             uint32_t now,bool continuous,ModeR2 mode){
    raw=net.old[0];
    if(mode==Off)return;
    if(mode==Original){
      original.apply(net,s,now,continuous);
      strength=original.strength;
      return;
    }
    bool command=fabsf(request-prevU)>.08f || fabsf(t.w-prevW)>.20f ||
      (request==0 && prevU!=0) || (t.w==0 && prevW!=0);
    bool pose=fabsf(t.h-prevH)>.0005f || fabsf(t.lean-prevLean)>.008f;
    prevU=request;prevW=t.w;prevH=t.h;prevLean=t.lean;
    float deviation=s.p-trim107(.5f*(net.hL+net.hR));
    // No suppression in the first 60 ms of a command step or fall recovery.
    bool recovery=fabsf(deviation)>9*rad || fabsf(s.gy)>2.f || fabsf(raw)>.80f ||
       (fabsf(deviation)>4*rad && s.gy*deviation>0 && fabsf(s.gy)>.35f);
    if(!continuous || command || recovery)guard=12;
    if(guard){--guard;clear(raw);return;}
    int next=s.gy>4*rad?1:s.gy< -4*rad?-1:sign;
    uint32_t gap=now-edge[0];
    if(next!=sign){
      if(!sign || gap<19000 || gap>66000)edges=0;
      else if(edges<6)++edges;
      for(int i=6;i>0;--i)edge[i]=edge[i-1];
      edge[0]=now;sign=next;
    } else if(gap>70000)edges=0;
    slow+=.12f*(raw-slow);
    float ac=raw-slow,correction=ac;
    bool locked=edges>=3;
    if(mode==Predict){
      // Estimate the full period over up to three cycles, interpolate at 5 ms.
      unsigned span=edges&~1u;
      float lag=span?float(edge[0]-edge[span])/(2500.f*span):0;
      locked=locked && lag>=7.6f && lag<=26.4f && valid>lag;
      if(locked){
        float predicted=delayed(history,lag);
        float rate=delayed(rates,lag);
        // Reject abrupt innovations instead of replaying them a cycle later.
        if(fabsf(ac-predicted)>.22f || fabsf(s.gy-rate)>.55f){
          clear(raw);return;
        }
        correction=ac*predicted>0?bound(predicted,fabsf(ac)):0;
      } else correction=0;
      history[head]=ac; rates[head]=s.gy;
      head=(head+1)&31; if(valid<32)++valid;
    }
    strength=bound(fmaxf(0.f,strength+(locked?.08f:-.0625f)));
    if(strength==0)return;
    float k=(request!=0 || t.u!=0)?.08f:t.w!=0?.18f:pose?.20f:.24f;
    float diff=bound(net.old[1],1-fabsf(raw));
    float common=bound(raw-k*strength*correction,1-fabsf(diff));
    net.old[0]=common;
    net.leftV=6.5f*(common+diff);net.rightV=6.5f*(common-diff);
  }
};

struct Assist107R2 {
  BoostR2 boost;
  Trim107 trim;
  DampingR2 damping;
  void reset(uint32_t now){*this=Assist107R2{};trim.start=now;}
  bool step(Control& net,SpeedLimit& limit,const Sample& raw,Target t,int ch,
            uint32_t now,bool continuous,bool healthy,float norm2,ModeR2 mode){
    const float request=t.u;
    t.u=limit.update(boost.update(ch,t.u,now,continuous));
    trim.observe(raw,t,(net.hL+net.hR)*.5f,net.hL-net.hR,norm2,now,continuous&&healthy);
    Sample s=raw;
    s.p-=trim.pitch;s.gz-=trim.yaw;
    if(!net.step(s,t))return false;
    damping.apply(net,s,t,request,now,continuous,mode);
    return isfinite(net.leftV)&&isfinite(net.rightV);
  }
};
}
