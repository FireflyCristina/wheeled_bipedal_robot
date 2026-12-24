#pragma once
// One UART writer on core 0. The policy producer never waits for queue space.
namespace trace104 {
struct Packet {
  uint32_t meta[27];
  float imu[6], attitude[5], wheel[2], input[28], rawLeg[2], action[4],
        volts[2], foc[2], leg[2], written[2];
  int16_t rc[5];
  uint16_t reserved;
  uint32_t hash;
};
static_assert(sizeof(Packet)==344,"Update trace104 decoder");
struct Line {unsigned size; char data[1024];};
static QueueHandle_t packets=nullptr,lines=nullptr;
static uint32_t sequence=0,drops=0;
static bool ready=false;
static void writer(void*){
  Packet p;
  Line line;
  for(;;){
    if(xQueueReceive(packets,&p,pdMS_TO_TICKS(5))==pdTRUE){
      auto bytes=reinterpret_cast<const uint8_t*>(&p);
      uint32_t h=2166136261u;
      for(size_t i=0;i<sizeof(p)-4;i++) h=(h^bytes[i])*16777619u;
      p.hash=h;
      Serial.write(bytes,sizeof(p));
    }
    if(xQueueReceive(lines,&line,0)==pdTRUE)
      Serial.write(reinterpret_cast<const uint8_t*>(line.data),line.size);
  }
}
static void init(){
  packets=xQueueCreate(32,sizeof(Packet));
  lines=xQueueCreate(2,sizeof(Line));
  ready=packets && lines && xTaskCreatePinnedToCore(writer,"trace104",4096,nullptr,1,nullptr,0)==pdPASS;
}
static void text(const char* data,unsigned n){
  static Line msg;
  if(!ready || n>sizeof(msg.data)) return;
  memcpy(msg.data,data,n); msg.size=n;
  xQueueSend(lines,&msg,0);
}
static void push(const Feedback& f,const Command& c,const p104::Control& net,const p104::Sample& s,
                 const int* ch,bool calibrated,bool evaluated,bool sent,uint32_t session,
                 uint32_t frame,uint32_t dispatch,uint32_t begin,uint32_t done,uint32_t committed,
                 uint32_t late,float rawCommon=0){
  if(!ready) return;
  const auto& a=f.imu[1]; const auto& l=f.wheel[1]; const auto& r=f.wheel[0];
  const uint32_t flags=unsigned(calibrated)|(unsigned(evaluated)<<1)|(unsigned(sent)<<2)|
      (unsigned(c.armed)<<3)|(unsigned(rcValid)<<4)|(unsigned(f.primaryMissing)<<5);
  Packet p{};
  const uint32_t meta[]={0x31423454u,++sequence,session,frame,a.timestamp,f.primaryReadUs,dispatch,
    begin,done,committed,flags,f.primarySamples,f.held,f.primaryMissed,f.imuErrors[1],f.legWrites,
    f.legFailures,late,drops,l.encoderAt,r.encoderAt,l.errors,r.errors,
    l.tracedSample,r.tracedSample,l.tracedAt,r.tracedAt};
  static_assert(sizeof(meta)==sizeof(p.meta),"trace104 meta");
  memcpy(p.meta,meta,sizeof(meta));
  const float imu[]={a.ax,a.ay,a.az,a.gx,a.gy,a.gz};
  const float attitude[]={s.p,s.r,s.gx,s.gy,s.gz};
  memcpy(p.imu,imu,sizeof(imu));
  memcpy(p.attitude,attitude,sizeof(attitude));
  if(evaluated){
#ifdef ASSIST_107R2
    // T4B1 spare word, center 32768, raw common before vibration control.
    p.meta[10]|=64u;
    p.reserved=uint16_t(32768+int(32767.f*rawCommon));
#endif
    p.wheel[0]=s.left; p.wheel[1]=s.right;
    memcpy(p.input,net.input,sizeof(p.input));
    memcpy(p.rawLeg,net.rawLeg,sizeof(p.rawLeg));
    memcpy(p.action,net.old,sizeof(p.action));
    p.volts[0]=net.leftV; p.volts[1]=net.rightV;
    p.leg[0]=net.hL*1000; p.leg[1]=net.hR*1000;
  }
  p.foc[0]=l.lastQ; p.foc[1]=r.lastQ;
  p.written[0]=f.legLeftMm; p.written[1]=f.legRightMm;
  for(int i=0;i<5;i++) p.rc[i]=ch[i];
  if(xQueueSend(packets,&p,0)!=pdTRUE) ++drops;
}
}
