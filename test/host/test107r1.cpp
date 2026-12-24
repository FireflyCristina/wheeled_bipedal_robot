#include <cassert>
#include <initializer_list>
#include <cstdio>
#include "assist_107.h"
using namespace p104;
static void near(float x,float y,float tol=1.e-5f){assert(fabsf(x-y)<tol);}
int main(){
  // Level values in NVS are measured before six-face compensation.
  float a[3];
  sixFace(.04034f,-.01022f,1.05939f,a);
  near(a[0],0);near(a[1],0);near(a[2],1);
  float x=.1075f,y=-.0032f,z=1.0571f;
  Level107 ref;
  ref.set(atan2f(x,hypotf(y,z)),atan2f(y,z),sqrtf(x*x+y*y+z*z));
  sixFace(x,y,z,a);
  Sample s{}; float zero[3]={};
  Attitude att;
  assert(att.update(a,zero,ref.pitch,ref.roll,.005f,s));
  near(s.p,0);near(s.r,0);
  near(trim107(.085f)/rad,-2.7655f);near(trim107(.135f)/rad,-1.7777f);
  uint32_t start=0xfff00000u;
  for(int d:{1,-1}){
    Boost107 b;
    int ch=d>0?184:1780;
    for(int i=0;i<=400;i++){
      float u=b.update(ch,.5f*d,start+i*5000u,true);
      near(u,d*(.5f+.1f*fminf(1.f,fmaxf(0.f,(i-200)/150.f))));
    }
    near(b.update(1000,0,start+2005000,true),0);
    near(b.update(ch,.5f*d,start+2010000,true),.5f*d);
    near(b.update(ch,.5f*d,start+4010000,false),.5f*d);
  }
  Assist107 assist;assist.reset(start);
  Trim107& tr=assist.trim;
  Target t{0,0,.1f,0};
  int i=0;
  auto feed=[&](int n,bool healthy=true){
    for(int k=0;k<n;k++,i++)
      tr.observe(s,t,.1f,0,1,start+5000u*i,healthy);
  };
  // Held during the entire guard. None of these values enter either window.
  s.p=0;s.gz=-3*rad;feed(400);
  assert(tr.stage==Trim107::Guard && !tr.n && !tr.accepted);
  s.p=trim107(.1f)+2*rad;
  s.gz=3*rad; s.right=.165f*rad/(2*radius);s.left=-s.right;
  feed(399);assert(!tr.accepted);
  feed(1,false);assert(!tr.pending && !tr.n);
  feed(200);s.p-=2*rad;feed(200);assert(!tr.accepted);
  s.p+=2*rad;feed(399);assert(!tr.accepted);feed(1);
  assert(tr.accepted);near(tr.goalP,2*rad);near(tr.goalY,2*rad);
  float before=tr.pitch;
  t.u=.15f;feed(600);near(tr.pitch,before);
  t.u=0;feed(200);near(tr.pitch,2*rad);near(tr.yaw,2*rad);
  assist.reset(0);assert(!tr.accepted);near(tr.pitch,0);near(tr.yaw,0);
  // A single transient cannot trigger damping. Sustained oscillation can.
  Control net;
  Damping107 damp;
  s.p=0;
  for(int j=0;j<200;j++){
    s.gy=(j/6%2?1:-1)*20*rad;
    net.old[0]=copysignf(.2f,s.gy);net.old[1]=.15f;
    damp.apply(net,s,5000*j,true);
    near((net.leftV-net.rightV)/13,.15f);
    if(j<18)near(damp.strength,0);
    if(j>50)assert(fabsf(net.old[0])<.2f);
  }
  near(damp.strength,1);
  s.gy=3;net.old[0]=.75f;damp.apply(net,s,1000000,true);
  near(net.old[0],.75f);near(damp.strength,0);
  puts("107R1 IMU, timing, biases, boost, damping and recovery OK");
}
