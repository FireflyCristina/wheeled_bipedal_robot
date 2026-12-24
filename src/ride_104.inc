// 104 Step 70. Preview uses the same inference path but cannot publish commands.
#ifdef ESP32
// Only called by the policy task while disarmed. Keep the last fault over USB reconnects.
static bool tripIO(RideTrip& record,bool write) {
  nvs_handle_t n;
  if(nvs_open("wheel9",write?NVS_READWRITE:NVS_READONLY,&n)!=ESP_OK)return false;
  size_t size=sizeof(record);
  bool ok=write ? nvs_set_blob(n,"trip104",&record,size)==ESP_OK && nvs_commit(n)==ESP_OK
                : nvs_get_blob(n,"trip104",&record,&size)==ESP_OK && size==sizeof(record);
  nvs_close(n);
  record.reason[sizeof(record.reason)-1]=0;
  return ok;
}
#endif
#ifdef TRACE_104
#include "trace_104.h"
#endif
void rideLoop(){
#ifdef ESP32
  static RideTrip previousTrip{};
  static const char* tripSource=tripIO(previousTrip,false)?"saved":"none";
#endif

  using namespace p104;
  static Control net;
  static SpeedLimit speedRef;
#ifdef ASSIST_107R1
#ifdef ASSIST_107R2
  static Assist107R2 assist;
#else
  static Assist107 assist;
#endif
  static Level107 imuLevel;
  static float norm2=1.f;
  static uint32_t legFailures=0,imuErrors=0;
#endif
  static Attitude att;
  static p104::Encoder enc[2];
  static Sample s{};
  static ride::Calibration cal;
  static ride::Level ref;
  static ride::Switch sw;
  static bool fixed=rideLevelIO(ref,false),saving=false;
  static const char* levelState=fixed?"saved":"boot";
  static uint32_t writesAtStart=0,stamp=0,peak=0,frames=0,late=0,computePeak=0,benchPeak=0,lastEncoder[2]={};
  static bool checked=false,ok=false;
  static Periodic report{micros()+500000,500000};
  static char line[1024],input[10];
  static unsigned used=0,pos=0,len=0;
#ifdef PREVIEW_104
  constexpr bool preview=true;
#else
  constexpr bool preview=false;
#endif
  if(!checked){
    uint16_t pulses[4];
    ok=net.actor.test();
    // With outputs still off, time a complete policy turn even on USB-only power.
    for(int j=0;ok && j<64;j++){
      const uint32_t begin=micros();
      ok=net.step(Sample{},Target{j%2?.1f:-.1f,.2f,.1f,0});
      benchPeak=max(benchPeak,uint32_t(micros()-begin));
    }
    net.reset();
    for(int duty:padDuty) ok=ok && duty>=40 && duty<=60;
    for(int h=85;h<=135;h++) ok=ok && pairPulses(h,h,pulses,legTrimDeg);
#ifdef TRACE_104
    trace104::init();
    if(!trace104::ready) Serial.println("trace104 init failed");
#endif
    checked=true;
  }
  receiveControls();
  const Feedback f=readFeedback();
  const Command c=readCommand();
#ifdef ESP32
  if(!c.armed && !c.legs) {
    portENTER_CRITICAL(&stateLock);
    const bool pending=tripPending;
    if(pending){previousTrip=rideTrip;tripPending=false;}
    portEXIT_CRITICAL(&stateLock);
    if(pending)tripSource=tripIO(previousTrip,true)?"current":"ram";
  }
#endif
  const int ch[]={channels[0],channels[1],channels[2],channels[3],channels[4]};
  const bool parked=!c.armed && !c.legs && rcValid && ch[4]>=120 && ch[4]<400;
  for(int i=0;i<16 && Serial.available();i++){
    int b=Serial.read();
    if(b=='\r'||b=='\n'){
      if(parked && used==5 && !memcmp(input,"level",5)){
        saving=true; cal={}; att.valid=false; sw.ready=false; levelState="measuring";
      }
      used=0;
    } else if(!parked) used=sizeof(input);
    else if(used<sizeof(input)) input[used++]=char(b);
  }
  if(saving && !parked){
    saving=false; cal={}; sw.ready=false; levelState="cancelled";
  }
  const auto& a=f.imu[1];
  const uint32_t now=micros(),gap=a.timestamp-stamp;
  const bool fresh=a.timestamp && now-a.timestamp<(c.armed?ride::recoveryUs:motionTimeoutUs);
  const bool tick=fresh && now-a.timestamp<motionTimeoutUs && stamp!=a.timestamp;
#ifdef TRACE_104
  uint32_t traceBegin=0,traceDone=0,traceCommit=0,traceSession=c.generation;
  bool traceSent=false,traceEval=false;
#endif
  bool good=true;
  if(tick){
    stamp=a.timestamp;
    if(!cal.done){
      if(gap>15000 && cal.n) cal.restart("gap");
      cal.add(a,fixed&&!saving?&ref:nullptr);
      if(cal.done){
        if(saving){
          saving=false;
          ride::Level candidate;
          candidate.pitch=cal.pitch; candidate.roll=cal.roll;
          if(!rideLevelIO(candidate,true)){levelState="write_failed"; cal={}; return;}
          fixed=true; ref=candidate; levelState="saved";
        }
#ifdef ASSIST_107R1
        // The NVS record holds raw gravity angles, not six-face angles.
        imuLevel.set(cal.pitch,cal.roll,cal.gravity);
#endif
        att.valid=false;
        shadowCalibrated.store(true);
      }
    }
    if(cal.done){
      if(gap>12000 && !c.armed) att.valid=false;
#ifdef ASSIST_107R1
      float acc[3];
      sixFace(a.ax,a.ay,a.az,acc);
      norm2=acc[0]*acc[0]+acc[1]*acc[1]+acc[2]*acc[2];
      const float pitchRef=imuLevel.pitch,rollRef=imuLevel.roll;
#else
      float acc[]={a.ax/cal.gravity,a.ay/cal.gravity,a.az/cal.gravity};
      const float pitchRef=cal.pitch,rollRef=cal.roll;
#endif
      float gyro[]={(a.gx-cal.rate[0])*rad,(a.gy-cal.rate[1])*rad,(a.gz-cal.rate[2])*rad};
      good=att.update(acc,gyro,pitchRef,rollRef,gap>15000?.005f:gap*1.e-6f,s);
      if(!good) att.valid=false;
    }
  }
  Target t{};
  const bool sticks=rcValid && targets(ch,t);
  const char* issue=!serviceReady?"scheduler":!ok?"selftest":!fresh?"imu":
    !cal.done?"hold_level":!good||!att.valid?"attitude":!f.pcaReady?"pca":
    !encodersFresh(f,now,c.armed)?"encoder":!f.wheelsAligned?"alignment":
    !sticks?"receiver":
    !digitalRead(drivePins[0].fault)||!digitalRead(drivePins[1].fault)?"driver":
    fabsf(s.p)>38*rad?"pitch_fall":fabsf(s.r)>fallAngle*rad?"roll_fall":
    fabsf(f.wheel[0].speed)>balance::wheelLimit(0)||fabsf(f.wheel[1].speed)>balance::wheelLimit(1)?"overspeed":nullptr;
  if(issue || (c.armed && ch[4]<=1600)){
    sw.ready=false;
    if(c.armed) stopOutputs(issue?issue:"CH5");
    if(preview){net.reset(); s.left=s.right=0;}
  } else if(tick){
    const bool start=!preview && !c.armed && sw.start(ch[4],!f.primaryMissing);
    if(start){
      writesAtStart=f.legWrites;
      net.reset(); frames=peak=late=computePeak=0;
    }
    if(start||c.armed||preview){
      const bool first=net.first;
#ifdef ASSIST_107R1
      bool healthy=!f.primaryMissing && f.legFailures==legFailures && f.imuErrors[1]==imuErrors;
      legFailures=f.legFailures; imuErrors=f.imuErrors[1];
#endif
      for(int i=0;i<2;i++){
        const auto& w=f.wheel[i];
        const uint32_t elapsed=w.encoderAt-lastEncoder[i];
#ifdef ASSIST_107R1
        healthy &= elapsed>0 && elapsed<10000;
#endif
        // A repeated encoder sample holds its last velocity until a fresh reading.
        if(!first && !elapsed) continue;
        lastEncoder[i]=w.encoderAt;
        const float omega=enc[i].sample(w.rawDeg,v8::rawForwardSign[i],first,first?.005f:elapsed*1.e-6f);
        if(i==0) s.right=omega; else s.left=omega;
      }
      const bool legTick=net.phase==0;
      // The bus owns PCA retries. Use the last successfully written leg targets.
      if(!preview && !first && f.legWrites!=writesAtStart){
        net.hL=f.legLeftMm*.001f;
        net.hR=f.legRightMm*.001f;
      }
      if(first) speedRef=SpeedLimit{};
#ifdef ASSIST_107R1
      const uint32_t begin=micros();
      if(first) assist.reset(stamp);
      const bool current=healthy && f.legWrites!=writesAtStart;
#ifdef ASSIST_107R2
      if(!assist.step(net,speedRef,s,t,ch[1],stamp,gap>=2500 && gap<=7500,current,norm2,selectedR2)){
#else
      if(!assist.step(net,speedRef,s,t,ch[1],stamp,gap>=2500 && gap<=7500,current,norm2)){
#endif
#else
      Target goal=t;
      goal.u=speedRef.update(t.u);
      const uint32_t begin=micros();
      if(!net.step(s,goal)){
#endif
        stopOutputs("invalid policy"); net.reset(); return;
      }
      ++frames;
      const uint32_t published=micros(),age=published-stamp;
#ifdef TRACE_104
      traceEval=true; traceBegin=begin; traceDone=published;
#endif
      computePeak=max(computePeak,published-begin);
      peak=max(peak,age);
      if(age>=5000) ++late; // diagnostic only, as in 055 the publish cutoff is 12 ms
#ifndef PREVIEW_104
      portENTER_CRITICAL(&stateLock);
      if(command.generation==c.generation && age<motionTimeoutUs && (start||command.armed)){
        if(start){
          ++command.generation;
#ifdef ESP32
          rideLive={}; rideLive.session=command.generation;
#endif
          command.armed=command.legs=true;
          command.mode=balance::Mode::Ride;
          memcpy(command.trim,legTrimDeg,sizeof(legTrimDeg));
          stopReason="running";
        }
#ifdef ESP32
        for(int j=0;j<5;j++)rideLive.ch[j]=ch[j];
        rideLive.pitch=s.p/rad; rideLive.roll=s.r/rad;
        rideLive.omegaR=s.right; rideLive.omegaL=s.left;
        rideLive.goal=t.lean/rad;
#endif
        command.volts[0]=net.rightV*v8::rawForwardSign[0]*f.wheel[0].direction;
        command.volts[1]=net.leftV*v8::rawForwardSign[1]*f.wheel[1].direction;
        if(legTick){
          command.left104=fminf(135.f,fmaxf(85.f,1000*net.hL));
          command.right104=fminf(135.f,fmaxf(85.f,1000*net.hR));
          ++command.legFrame104;
        }
        command.updatedAt=command.voltageAt=published;
        command.sampleAt=stamp; command.imuReadUs=f.primaryReadUs;
#ifdef TRACE_104
        traceSent=true; traceSession=command.generation; traceCommit=micros();
#endif
      }
      portEXIT_CRITICAL(&stateLock);
#endif
    }
  }
#ifdef TRACE_104
  if(tick) trace104::push(f,c,net,s,ch,cal.done,traceEval,traceSent,traceSession,
                          frames,now,traceBegin,traceDone,traceCommit,late
#ifdef ASSIST_107R2
                          ,assist.damping.raw
#endif
                          );
#endif
  if(report.due(now) && pos==len){
    portENTER_CRITICAL(&stateLock);
    const char* why=stopReason;
    const bool running=command.armed;
    portEXIT_CRITICAL(&stateLock);
    int n=snprintf(line,sizeof(line),
#ifdef ASSIST_107R2
      "107R2/20 RC600 "
#elif defined(ASSIST_107R1)
      "107R1/20 "
#elif defined(MODEL_107)
      "107/20 "
#elif defined(MODEL_106)
      "106/55 "
#else
      "104/70 "
#endif
      "D8 %s loop=055 state=%s reason=%s EN=%d%d OE=%d level_ref=%s cal=%u ch=%d,%d,%d,%d,%d "
      "cmd=%.3f,%.3f,%.1f,%.1f u_ref=%.3f pr=%.2f,%.2f gyro=%.2f,%.2f,%.2f wheelLR=%.2f,%.2f "
      "VLR=%.2f,%.2f legLR=%.1f,%.1f park_mm=%.1f heading=%.3f frames=%lu peak_us=%lu compute_us=%lu bench_us=%lu late=%lu missed=%lu writes=%lu held=%lu pca_err=%lu apply_us=%lu,%lu\n",
      preview?"SHADOW":"LIVE",issue?issue:preview?"PREVIEW":running?"RUN":sw.ready?"READY":"CH5_UP",why,
      digitalRead(drivePins[0].enable),digitalRead(drivePins[1].enable),digitalRead(v8::pcaOe),levelState,cal.n,
      ch[0],ch[1],ch[2],ch[3],ch[4],t.u,t.w,t.h*1000,t.lean/rad,speedRef.value,s.p/rad,s.r/rad,s.gx,s.gy,s.gz,
      s.left,s.right,net.leftV,net.rightV,net.hL*1000,net.hR*1000,net.park*1000,net.heading,
      (unsigned long)frames,(unsigned long)peak,(unsigned long)computePeak,(unsigned long)benchPeak,(unsigned long)late,(unsigned long)f.primaryMissed,
      (unsigned long)f.legWrites,(unsigned long)f.held,(unsigned long)f.legFailures,(unsigned long)f.wheel[1].maxApply,(unsigned long)f.wheel[0].maxApply);
    len=n>0?min(unsigned(n),unsigned(sizeof(line)-1)):0; pos=0;
#ifdef ASSIST_107R1
    if(running && len<sizeof(line)-1){
      int size=snprintf(line+len,sizeof(line)-len,
        "assist stage=%u valid=%d pitch_deg=%.3f yaw_dps=%.3f damping=%.2f\n",
        unsigned(assist.trim.stage),int(assist.trim.accepted),assist.trim.pitch/rad,
        assist.trim.yaw/rad,assist.damping.strength);
      if(size>0)len+=min(unsigned(size),unsigned(sizeof(line)-1-len));
#ifdef ASSIST_107R2
      if(len<sizeof(line)-1){
        int extra=snprintf(line+len,sizeof(line)-len,"mode=%u common_raw=%.4f common_applied=%.4f\n",
          unsigned(selectedR2),assist.damping.raw,net.old[0]);
        if(extra>0)len+=min(unsigned(extra),unsigned(sizeof(line)-1-len));
      }
#endif
    }
#endif
#ifdef ESP32
    if(!running && previousTrip.reason[0] && len<sizeof(line)-1) {
      const auto& t=previousTrip;
      int count=snprintf(line+len,sizeof(line)-len,
        "trip104 source=%s session=%lu reason=[%s] ch=%d,%d,%d,%d,%d pr=%.2f,%.2f "
        "goal=%.2f legsLR=%.2f,%.2f radRL=%.2f,%.2f qRL=%.2f,%.2f age_us_ABIC=%lu,%lu,%lu,%lu\n",
        tripSource,(unsigned long)t.session,t.reason,t.ch[0],t.ch[1],t.ch[2],t.ch[3],t.ch[4],
        t.pitch,t.roll,t.goal,t.left,t.right,t.omegaR,t.omegaL,t.qR,t.qL,
        (unsigned long)t.ageA,(unsigned long)t.ageB,(unsigned long)t.ageImu,(unsigned long)t.ageCmd);
      if(count>0)len+=min(unsigned(count),unsigned(sizeof(line)-1-len));
    }
#endif
  }
#ifdef TRACE_104
  if(pos<len){trace104::text(line,len);pos=len;}
#else
  unsigned bytes=min(len-pos,unsigned(max(0,Serial.availableForWrite())));
  if(bytes) pos+=Serial.write((const uint8_t*)line+pos,bytes);
#endif
  ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(2));
}
