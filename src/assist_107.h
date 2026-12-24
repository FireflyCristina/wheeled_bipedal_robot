#pragma once
#include <stdint.h>
#include "policy_104.h"

namespace p104 {
// Main IMU #2. Preserve the raw level record shared with the 107 rollback.
inline void sixFace(float x,float y,float z,float* a){
  a[0]=(x-.04034f)/1.00520f;
  a[1]=(y+.01022f)/1.00535f;
  a[2]=(z-.04914f)/1.01025f;
}
struct Level107 {
  float pitch=0,roll=0;
  void set(float p,float r,float magnitude){
    float a[3];
    sixFace(magnitude*sinf(p),magnitude*cosf(p)*sinf(r),magnitude*cosf(p)*cosf(r),a);
    pitch=atan2f(a[0],hypotf(a[1],a[2]));
    roll=atan2f(a[1],a[2]);
  }
};
inline float trim107(float h){
  // pitch_104.mechanical_trim, equal legs, x=0, 85..135 mm.
  static const float table[]={-2.7655f,-2.6220f,-2.4921f,-2.3740f,-2.2663f,-2.1676f,
    -2.0769f,-1.9934f,-1.9161f,-1.8444f,-1.7777f};
  float x=fminf(10.f,fmaxf(0.f,(h-.085f)*200.f));
  int i=x>=10?9:int(x);
  return rad*(table[i]+(x-i)*(table[i+1]-table[i]));
}
struct Boost107 {
  int direction=0;
  uint32_t since=0;
  float update(int ch,float u,uint32_t now,bool continuous,float top=.60f){
    int d=ch<=240?1:ch>=1760?-1:0;
    if(!continuous || !d || direction!=d){
      direction=d; since=now;
    }
    if(!d || d*u<=0) return u;
    uint32_t held=now-since;
    if(held<=1000000u) return u;
    if(held>=1750000u) since=now-1750000u;
    return u+(d*top-u)*fminf(1.f,float(held-1000000u)/750000.f);
  }
};
struct Trim107 {
  enum Stage {Guard,Waiting,Collect,Confirm,Tracking};
  Stage stage=Guard;
  uint32_t start=0;
  unsigned n=0;
  bool pending=false,accepted=false;
  float pitch=0,yaw=0,goalP=0,goalY=0,prevP=0,prevY=0;
  float sumP=0,sumY=0,sumV=0,sumG=0,sumRate=0,sumNorm=0;
  float baseH=0,baseCmd=0,baseP=0;
  void discard(){
    n=0; pending=false; stage=Waiting;
  }
  // Only pre-correction signals enter the estimator. Never update persistent storage.
  void observe(const Sample& s,const Target& t,float h,float asym,float norm2,
               uint32_t now,bool healthy){
    if(stage==Guard && uint32_t(now-start)<2000000u) return;
    if(!healthy || t.u!=0 || t.w!=0 || t.lean!=0 || fabsf(asym)>.003f ||
       fabsf(s.r)>.08f || fabsf(s.gy)>2.f || fabsf(s.gz)>.6f ||
       norm2<.55f || norm2>1.55f || !isfinite(norm2) ||
       fabsf((s.left+s.right)*.5f*radius)>.25f){
      discard(); return;
    }
    if(!n && !pending){baseH=h; baseCmd=t.h; baseP=s.p;}
    if(fabsf(h-baseH)>.002f || fabsf(t.h-baseCmd)>.001f || fabsf(s.p-baseP)>.045f){
      discard();return;
    }
    if(!n) sumP=sumY=sumV=sumG=sumRate=sumNorm=0;
    stage=pending?Confirm:Collect;
    sumP+=s.p-trim107(h);
    sumY+=s.gz-(s.right-s.left)*(radius/.165f);
    sumV+=(s.right+s.left)*(.5f*radius);
    sumG+=s.gz;
    sumRate+=s.gy;
    sumNorm+=norm2;
    if(++n>=200){
      const float p=sumP/200,y=sumY/200;
      n=0;
      if(fabsf(sumV/200)>.025f || fabsf(sumG/200)>5*rad ||
         fabsf(sumRate/200)>1.5f*rad || fabsf(sumNorm/200-1)>.09f ||
         fabsf(p)>4*rad || fabsf(y)>4*rad){
        discard(); return;
      }
      if(pending && fabsf(p-prevP)<.45f*rad && fabsf(y-prevY)<.55f*rad){
        float a=bound((p+prevP)*.5f,3*rad), b=bound((y+prevY)*.5f,3*rad);
        if(fabsf(a)<.15f*rad) a=0;
        if(fabsf(b)<.15f*rad) b=0;
        goalP=accepted?goalP+.2f*(a-goalP):a;
        goalY=accepted?goalY+.2f*(b-goalY):b;
        accepted=true; pending=false; stage=Tracking;
      } else {
        prevP=p; prevY=y; pending=true; stage=Confirm;
      }
    }
    // Slew only while the quiet gate stays open. Keep corrections during motion.
    pitch+=bound(goalP-pitch,.0125f*rad);
    yaw+=bound(goalY-yaw,.0125f*rad);
  }
};
struct Damping107 {
  int sign=0,edges=0;
  uint32_t last=0;
  float strength=0,slow=0;
  void apply(Control& net,const Sample& s,uint32_t now,bool continuous){
    float raw=net.old[0];
    // Bypass on recovery and on time discontinuities.
    if(!continuous || fabsf(s.p)>12*rad || fabsf(s.gy)>2.f || fabsf(raw)>.8f){
      *this=Damping107{};slow=raw;return;
    }
    int next=s.gy>4*rad?1:s.gy< -4*rad?-1:sign;
    uint32_t gap=now-last;
    if(next!=sign){
      edges=sign && gap>=19000 && gap<=66000 ? (edges<3?edges+1:3):0;
      sign=next;last=now;
    } else if(gap>80000) edges=0;
    strength=fminf(1.f,fmaxf(0.f,strength+(edges>=3?.08f:-.006f)));
    slow+=.12f*(raw-slow);
    float common=raw-.24f*strength*(raw-slow);
    float diff=bound(net.old[1],1-fabsf(raw));
    common=bound(common,1-fabsf(diff));
    net.old[0]=common;
    net.leftV=6.5f*(common+diff); net.rightV=6.5f*(common-diff);
  }
};
struct Assist107 {
  Boost107 boost;
  Trim107 trim;
  Damping107 damping;
  void reset(uint32_t now){
    *this=Assist107{}; trim.start=now;
  }
  bool step(Control& net,SpeedLimit& limit,const Sample& raw,Target t,int ch,
            uint32_t now,bool continuous,bool healthy,float norm2,float top=.60f){
    t.u=limit.update(boost.update(ch,t.u,now,continuous,top));
    trim.observe(raw,t,(net.hL+net.hR)*.5f,net.hL-net.hR,norm2,now,continuous&&healthy);
    Sample s=raw;
    s.p-=trim.pitch;
    s.gz-=trim.yaw;
    if(!net.step(s,t))return false;
    damping.apply(net,s,now,continuous);
    return isfinite(net.leftV)&&isfinite(net.rightV);
  }
};
}
