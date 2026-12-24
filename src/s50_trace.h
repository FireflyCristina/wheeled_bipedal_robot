#pragma once
// Single producer and consumer in rideLoop. No UART operations under stateLock.
namespace trace50 {
static_assert(s3weights::frames==8 && S3_SPEED_LIMIT_MPS==.5f,"Expected S50 H8");
struct Packet {
  uint32_t meta[18];
  float x[18], network[4], held[4], imu[6], speed[2], degrees[2], logical[2],
        motor[2], foc[2], trim, correction, steering, travel, height, roll;
  uint16_t rc[4], smooth[4];
  uint32_t hash;
};
static_assert(sizeof(Packet)==284,"Update decoder");
static Packet ring[32];
static uint32_t head=0,tail=0,dropped=0;
static size_t offset=0;
inline bool pending() {return head!=tail;}
inline void drain() {
  if(!pending()) return;
  const int freeBytes=Serial.availableForWrite();
  if(freeBytes<512) return;
  const uint8_t* bytes=reinterpret_cast<const uint8_t*>(&ring[tail%32]);
  offset+=Serial.write(bytes+offset,sizeof(Packet)-offset);
  if(offset==sizeof(Packet)) {++tail; offset=0;}
}
inline void push(uint32_t session,uint32_t frame,uint32_t stamp,uint32_t published,
                 const Feedback& f,const s3actor::Controller& policy,const s3actor::Sample& s,
                 const int* ch,const int* smooth,const float* logical,const float* motor,
                 float trim,float correction,const s3actor::Output& out) {
  if(head-tail>=32) {++dropped;return;}
  const auto& a=f.imu[1];
  const auto& r=f.wheel[0]; const auto& l=f.wheel[1];
  Packet& p=ring[head%32];
  const uint32_t meta[]={0x31543553u,session,frame,stamp,published,f.primaryReadUs,f.held,
    dropped,f.imuErrors[1],f.legWrites,r.encoderAt,l.encoderAt,r.errors,l.errors,
    r.tracedSample,l.tracedSample,r.tracedAt,l.tracedAt};
  memcpy(p.meta,meta,sizeof(meta));
  memcpy(p.x,policy.x,sizeof(p.x));
  memcpy(p.network,policy.network,sizeof(p.network));
  memcpy(p.held,policy.last,sizeof(p.held));
  const float imu[]={a.ax,a.ay,a.az,a.gx,a.gy,a.gz};
  memcpy(p.imu,imu,sizeof(imu));
  p.speed[0]=s.right;p.speed[1]=s.left;
  for(int i=0;i<2;++i) {
    p.degrees[i]=f.wheel[i].rawDeg;
    p.logical[i]=logical[i];p.motor[i]=motor[i];p.foc[i]=f.wheel[i].lastQ;
  }
  p.trim=trim;p.correction=correction;p.steering=policy.steering;p.travel=s.travel;
  p.height=out.heightMm;p.roll=out.rollDeg;
  for(int i=0;i<4;++i) {p.rc[i]=ch[i];p.smooth[i]=smooth[i];}
  uint32_t h=2166136261u;
  const auto* bytes=reinterpret_cast<const uint8_t*>(&p);
  for(size_t i=0;i<sizeof(Packet)-4;++i) h=(h^bytes[i])*16777619u;
  p.hash=h;
  ++head;
}
}
