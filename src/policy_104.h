#pragma once
#include <math.h>
#include <string.h>
#if defined(MODEL_106)
#ifndef FIXED_PHASE_104
#error 106 requires fixed phase
#endif
#ifdef MODEL_107
#include "weights_107.h"
#else
#include "weights_106.h"
#endif
#else
#include "weights_104.h"
#endif

namespace p104 {
constexpr float rad=.01745329252f, radius=.02987055406f;
inline float bound(float x,float a=1.f){return fminf(a,fmaxf(-a,x));}
struct Target { float u,w,h,lean; };
inline bool channelValid(int ch){return ch>=64 && ch<=2020;}
inline bool targets(const int* ch,Target& t) {
  float stick[4];
  for(int i=0;i<4;i++){
    if(!channelValid(ch[i])) return false;
#ifdef ASSIST_107R2
    // COM7 2026-12-22, trimmers centered. CH3 unchanged, CH4 endpoints nominal.
    static constexpr int center[]={985,1024,1000,1014};
    static constexpr int low[]={184,200,200,200};
    static constexpr int high[]={1784,1800,1800,1800};
    constexpr int dead=35;
    const int x=ch[i]-center[i];
    const int span=x<0 ? center[i]-low[i] : high[i]-center[i];
    stick[i]=x < -dead ? bound(float(x+dead)/(span-dead)) :
             x > dead ? bound(float(x-dead)/(span-dead)) : 0.f;
#else
    const float x=ch[i]-1000.f;
    stick[i]=copysignf(fminf(1.f,fmaxf(0.f,(fabsf(x)-35.f)/765.f)),x);
#endif
  }
  t.u=-.5f*stick[1]; t.w=-1.2f*stick[0]; t.lean=-12*rad*stick[3];
  const float room=.0825f*fabsf(sinf(t.lean));
  t.h=fmaxf(.085f+room,fminf(.135f-room,.1f+stick[2]*(stick[2]>=0?.035f:.015f)));
  return true;
}
// RC only. Never filter the stop switch, fault trips, or balancing torque.
struct SpeedLimit {
  float value=0;
  bool active=false;
  float update(float u){
    constexpr float delta=1.5f*.005f;
    const float gap=u-value;
#ifdef MODEL_106
    constexpr float jump=.35f; // Include sudden full-stick starts in the existing slew limit.
#else
    constexpr float jump=.5f;
#endif
    if((fabsf(value)>.35f && gap*value<0) || fabsf(gap)>jump) active=true;
    if(fabsf(gap)<=delta) active=false;
    value=active ? value+bound(gap,delta) : u;
    return value;
  }
};
struct Sample {float p,r,gx,gy,gz,left,right;};
struct Attitude {
  float up[3]={0,0,1},last[3]={};
  bool valid=false;
  // levelPitch is positive nose up in the existing NVS record.
  bool update(const float* acc,const float* gyro,float levelPitch,float levelRoll,float dt,Sample& s){
    const float cp=cosf(levelPitch),sp=sinf(levelPitch),cr=cosf(levelRoll),sr=sinf(levelRoll);
    auto rotate=[&](const float* v,float* o){
      float z=sr*v[1]+cr*v[2];
      o[0]=cp*v[0]-sp*z; o[1]=cr*v[1]-sr*v[2]; o[2]=sp*v[0]+cp*z;
    };
    float a[3],g[3],mid[3],u[3];
    rotate(acc,a); rotate(gyro,g);
    for(int i=0;i<3;i++){
      if(!isfinite(a[i])||!isfinite(g[i])) return false;
      mid[i]=(last[i]+g[i])*.5f;
      last[i]=g[i];
    }
    for(int i=0;i<3;i++){
      int j=(i+1)%3,k=(i+2)%3;
      u[i]=valid?up[i]-dt*(mid[j]*up[k]-mid[k]*up[j])+.002f*a[i]:a[i];
    }
    float norm=sqrtf(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
    if(!(norm>.5f) || !isfinite(norm)) return false;
    for(int i=0;i<3;i++) up[i]=u[i]/norm;
    s.p=atan2f(-up[0],hypotf(up[1],up[2])); s.r=atan2f(up[1],up[2]);
    s.gx=g[0]; s.gy=g[1]; s.gz=g[2];
    valid=true; return true;
  }
};
struct Encoder {
  float raw=0,omega=0;
  float sample(float deg,int sign,bool first,float dt){
    float diff=remainderf(deg-raw,360.f)*rad*sign;
    raw=deg; omega=first?0.f:.65f*diff/dt+.35f*omega;
    return omega;
  }
};

// Keep scratch space off the Arduino loop stack. Only the policy task calls infer.
struct Actor {
  static constexpr int width=weights104::width;
  static_assert(width%4==0,"unrolled dense layers");
  float evenX[72],oddX[72],h[width],reflected[width],z[width];
  // Arduino adds -Os after the project flags. Optimize the hot matrix loop locally.
  __attribute__((optimize("O3"))) static void dense(const float* x,int n,const float* w,const float* b,float* y,int m,bool hidden){
    for(int j=0;j<m;j++){
      float a=b[j],c=0,d=0,e=0;
      for(int i=0;i<n;i+=4,w+=4){
        a+=x[i]*w[0]; c+=x[i+1]*w[1]; d+=x[i+2]*w[2]; e+=x[i+3]*w[3];
      }
      float v=(a+c)+(d+e);
      y[j]=hidden?tanhf(v):v;
    }
  }
  // MLP mirror pairs share the first layer. 144*8 + 2*(8*8 + 8*4) = 1344 MAC.
  bool infer(const float* x,float* y){
    using namespace weights104;
    for(int k=0;k<6;k++){
      const float* f=x+k*28;
      for(int j=0;j<28;j++) if(!isfinite(f[j])) return false;
      if(f[18]!=0 || f[19]!=0 || f[20]!=0 || f[21]!=0) return false;
      const float e[]={f[0],f[1],f[5]+f[6],f[7],f[9],f[10],f[12],f[14],f[16],f[24],f[25],f[27]};
      const float o[]={f[2],f[3],f[4],f[5]-f[6],f[8],f[11],f[13],f[15],f[17],f[22],f[23],f[26]};
      memcpy(evenX+12*k,e,sizeof(e)); memcpy(oddX+12*k,o,sizeof(o));
    }
    static_assert(width==8,"104 deployment budget");
    const float zero[width]={};
    dense(evenX,72,even,b0,h,width,false);
    dense(oddX,72,odd,zero,reflected,width,false);
    for(int i=0;i<width;i++){
      float e=h[i],o=reflected[i];
      h[i]=tanhf(e+o); reflected[i]=tanhf(e-o);
    }
    float b[4];
    dense(h,width,w1,b1,z,width,true);
    dense(z,width,w2,b2,y,4,false);
    dense(reflected,width,w1,b1,z,width,true);
    dense(z,width,w2,b2,b,4,false);
    for(int i=0;i<4;i++){
      y[i]=tanhf(.5f*(y[i]+(i%2?-b[i]:b[i])));
      if(!isfinite(y[i])) return false;
    }
    y[4]=y[5]=0;
    return true;
  }
  bool test(){
    float y[6];
    if(!infer(weights104::probe,y)) return false;
    for(int i=0;i<6;i++) if(fabsf(y[i]-weights104::expected[i])>1.e-4f) return false;
    return true;
  }
};
struct Control {
  Actor actor;
#ifdef TRACE_104
  float rawLeg[2]={};
#endif
  float frames[21][28],input[168],old[6]={0,0,-.4f,0,0,0};
  float odo=0,anchor=0,heading=0,cross=0,prevU=0,prevW=0,park=0;
  float leftV=0,rightV=0,hL=.1f,hR=.1f;
  unsigned head=0,phase=0;
  bool first=true;
  void reset(){
    odo=anchor=heading=cross=prevU=prevW=park=leftV=rightV=0;
    hL=hR=.1f; head=phase=0; first=true;
    memset(old,0,sizeof(old)); old[2]=-.4f;
  }
  bool step(const Sample& s,const Target& t){
    float v=(s.left+s.right)*.5f*radius;
    odo+=.005f*v;
    if(t.u==0 && prevU!=0) anchor=odo;
    park=t.u==0?odo-anchor:0.f;
    heading+=.005f*(s.gz-prevW);
    cross+=.005f*v*sinf(heading);
    // Only mask the observation. Keep the actual four-tick servo scheduler running.
#ifdef FIXED_PHASE_104
    const float observedPhase=.5f;
#else
    const float observedPhase=phase/3.f;
#endif
    float f[28]={s.p/.15f,s.gy/2,s.r/.15f,s.gx/2,s.gz/2,s.left/20,s.right/20,
      ((hL+hR)*.5f-.1f)/.025f,(hL-hR)/.034f,park/.15f,t.u/.5f,t.w/2,
      (t.h-.1f)/.025f,t.lean/.2f,old[0],old[1],old[2],old[3],old[4],old[5],
      0,0,heading/.6f,cross/.2f,t.u==0?1.f:0.f,prevU/.5f,prevW/2,observedPhase};
    for(float& value:f){
      if(!isfinite(value)) return false;
      value=bound(value,5);
    }
    prevU=t.u; prevW=t.w;
    if(first){for(auto& row:frames) memcpy(row,f,sizeof(f)); first=false;}
    memcpy(frames[head],f,sizeof(f));
    const unsigned lags[]={0,1,2,4,10,20};
    for(int k=0;k<6;k++) memcpy(input+28*k,frames[(head+21-lags[k])%21],sizeof(f));
    head=(head+1)%21;
    float y[6];
    if(!actor.infer(input,y)) return false;
#ifdef TRACE_104
    rawLeg[0]=y[2]; rawLeg[1]=y[3];
#endif
    old[0]=y[0]; old[1]=y[1];
    float d=bound(y[1],1-fabsf(y[0]));
    leftV=6.5f*(y[0]+d); rightV=6.5f*(y[0]-d);
    if(phase==0){
      memcpy(old+2,y+2,4*sizeof(float));
      float h=.11f+.025f*y[2];
      float side=bound(.0825f*sinf(12*rad*y[3]),fminf(h-.085f,.135f-h));
      hL+=bound(h+side-hL,.001f); hR+=bound(h-side-hR,.001f);
    }
    phase=(phase+1)%4;
    return true;
  }
};
}
