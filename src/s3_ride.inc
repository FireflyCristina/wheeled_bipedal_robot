#ifdef S50_TRACE
#include "s50_trace.h"
#endif
// Production loop. No console motion commands or automatic wheel alignment.
void rideLoop() {
  static ride::Calibration cal;
  static ride::Level reference;
  static bool fixed=rideLevelIO(reference,false), capturing=false;
  static const char* levelStatus=fixed?"saved":"boot";
  static ride::Switch sw;
  static s3actor::Controller policy;
  static ride::BalancePoint assist;
  static ride::StickRamp ramp;
  static float correction=0,peakPitch=0,peakRoll=0;
  static s3actor::Sample s{};
  static s3actor::Output out{};
  static uint32_t stamp=0,first=0,frames=0,agePeak=0,session=0;
  static float raw[2]={},travel=0;
  static bool checked=false,ok=false;
  static Periodic report{micros()+500000,500000};
  static char line[800];
  static size_t pos=0,length=0;
  if(!checked) {
    uint16_t pulses[4]; float y[4];
    ok=s3actor::infer(s3weights::probe,y) &&
       legPulses(v8::legHomeMm,0,pulses) && legPulses(v8::legMinMm,0,pulses) &&
       legPulses(v8::legMaxMm,0,pulses);
    for(int i=0;ok && i<4;i++) ok=fabsf(y[i]-s3weights::expected[i])<1e-4f;
    for(int duty:padDuty) ok=ok && duty>=40 && duty<=60;
    checked=true;
  }
  receiveControls();
  const Feedback f=readFeedback();
  const Command c=readCommand();
  // Only accept a complete line while parked. Recalibration never arms a drive.
  static char input[12];
  static unsigned used=0;
  const bool parked=!c.armed && !c.legs && rcValid && channels[4]>=120 && channels[4]<400;
  for(int count=0;count<16 && Serial.available();++count) {
    const int b=Serial.read();
    if(b=='\n' || b=='\r') {
      if(parked && used==5 && !memcmp(input,"level",5)) {
        capturing=true; levelStatus="measuring"; cal={}; sw.ready=false;
      }
      used=0;
    } else if(!parked) used=sizeof(input);
    else if(used<sizeof(input)) input[used++]=char(b);
  }
  if(capturing && !parked) {
    capturing=false; levelStatus="cancelled"; cal={}; sw.ready=false;
  }
  const auto& a=f.imu[1];
  const uint32_t now=micros();
  const bool fresh=a.timestamp && now-a.timestamp<(c.armed?ride::recoveryUs:motionTimeoutUs);
  const bool sample=fresh && now-a.timestamp<motionTimeoutUs && stamp!=a.timestamp;
  const float dtPolicy=(a.timestamp-stamp)*1e-6f;
  if(sample) {
    const float dt=dtPolicy;
    const bool gap=!stamp || dt>.015f;
    const bool initialize=(gap && !c.armed) || !cal.done;
    stamp=a.timestamp;
    if(!cal.done) {
      if(gap && cal.n) cal.restart("gap");
      cal.add(a,fixed && !capturing?&reference:nullptr);
      if(cal.done) {
        if(capturing) {
          capturing=false;
          ride::Level candidate;
          candidate.pitch=cal.pitch; candidate.roll=cal.roll;
          if(!rideLevelIO(candidate,true)) {
            levelStatus="write_failed"; cal={}; return;
          }
          fixed=true; reference=candidate; levelStatus="saved";
        }
        first=now-shadowStart;
        shadowCalibrated.store(true);
      }
    }
    if(cal.done) {
      const float gx=a.gx-cal.rate[0], gy=a.gy-cal.rate[1], gz=a.gz-cal.rate[2];
      const float norm=hypotf(a.ay,a.az);
      s.pitchRate=(norm>.5f?(a.ay*gz-a.az*gy)/norm:-gy)*s3actor::rad;
      s.rollRate=gx*s3actor::rad;
      s.yawRate=-gz*s3actor::rad;
      const float p=atan2f(a.ax,norm)-cal.pitch, r=atan2f(a.ay,a.az)-cal.roll;
      const bool dynamic=cal.dynamicAcceleration(a.ax*a.ax+norm*norm) || fabsf(p-s.pitch)>.0873f;
      const float integration=gap?.005f:dt;
      const float k=initialize?1.f:integration/(integration+(dynamic?1.2f:.35f));
      s.pitch=(1-k)*(s.pitch+integration*s.pitchRate)+k*p;
      s.roll=(1-k)*(s.roll+integration*s.rollRate)+k*r;
    }
  }
  const int ch5=channels[4];
  const char* issue=!serviceReady?"scheduler":!ok?"selftest":!fresh?"imu":
    !cal.done?"hold_level":!f.pcaReady?"pca":!encodersFresh(f,now)?"encoder":
    !f.wheelsAligned?"alignment":!rcValid?"receiver":
    !digitalRead(drivePins[0].fault) || !digitalRead(drivePins[1].fault)?"driver":
    fabsf(s.pitch)>38.f*s3actor::rad?"pitch_fall":
    fabsf(s.roll)>fallAngle*s3actor::rad?"roll_fall":
    fabsf(f.wheel[0].speed)>balance::wheelLimit(0) ||
    fabsf(f.wheel[1].speed)>balance::wheelLimit(1)?"overspeed":nullptr;
  if(c.armed) {
    peakPitch=fmaxf(peakPitch,fabsf(s.pitch)/s3actor::rad);
    peakRoll=fmaxf(peakRoll,fabsf(s.roll)/s3actor::rad);
    sw.ready=false;
    if(ch5<=1600 || issue) {
      stopOutputs(issue?issue:"CH5");
      return;
    }
  } else if(!sample && issue) sw.ready=false;
  if(sample && !issue) {
    const bool start=!c.armed && sw.start(ch5,!f.primaryMissing);
    if(start || c.armed) {
      if(start) {
        policy.reset(); assist={}; ramp={}; travel=0; frames=agePeak=0;
        peakPitch=peakRoll=0;
        for(int i=0;i<2;i++) raw[i]=f.wheel[i].rawDeg;
      }
      for(int i=0;i<2;i++) {
        travel+=remainderf(f.wheel[i].rawDeg-raw[i],360.f)*s3actor::rad*.01575f*v8::rawForwardSign[i];
        raw[i]=f.wheel[i].rawDeg;
      }
      s.travel=travel;
      s.right=f.wheel[0].speed*v8::rawForwardSign[0]*f.wheel[0].direction;
      s.left=f.wheel[1].speed*v8::rawForwardSign[1]*f.wheel[1].direction;
      s.heightLeft=.001f*(start?v8::legHomeMm:f.legLeftMm);
      s.heightRight=.001f*(start?v8::legHomeMm:f.legRightMm);
      const int ch[]={channels[0],channels[1],channels[2],channels[3]};
      int smooth[4];
#ifdef S3_COORDINATED
      ramp.advance(ch,start?.005f:dtPolicy,smooth,true);
#else
      ramp.advance(ch,start?.005f:dtPolicy,smooth);
#endif
      const bool valid=s3actor::targets(ch,s) && s3actor::targets(smooth,s);
      assist.update(start?.005f:dtPolicy,s.speedTarget==0 && s.yawTarget==0,travel,
                    s.pitch/s3actor::rad,s.pitchRate/s3actor::rad,s.right,s.left);
      s3actor::Sample adjusted=s;
#ifdef S3_CASCADE_ENCODER
      adjusted.right=f.wheel[0].policySpeed*v8::rawForwardSign[0];
      adjusted.left=f.wheel[1].policySpeed*v8::rawForwardSign[1];
#endif
      adjusted.pitch-=assist.trim*s3actor::rad;
#ifdef S3_HEADING_PROFILE
      adjusted.trimRad=assist.trim*s3actor::rad;
      adjusted.dt=start?.005f:dtPolicy;
#endif
      if(!valid || !policy.step(adjusted,out)) {
        stopOutputs("invalid action");
      } else {
        const uint32_t published=micros();
        correction=ride::commonAssist(6.5f*policy.last[0])+
                   assist.recovery(s.pitch/s3actor::rad,s.pitchRate/s3actor::rad,s.right,s.left);
        const float common=balance::clip(6.5f*policy.last[0]+correction,6.5f);
        const float diff=balance::clip(6.5f*policy.last[1]+policy.steering,6.5f-fabsf(common));
        const float logical[]={common-diff,common+diff};
        peakPitch=fmaxf(peakPitch,fabsf(s.pitch)/s3actor::rad);
        peakRoll=fmaxf(peakRoll,fabsf(s.roll)/s3actor::rad);
        float volts[2];
        for(int i=0;i<2;i++)
          volts[i]=logical[i]*v8::rawForwardSign[i]*f.wheel[i].direction;
#ifdef S50_TRACE
        bool sent=false;
#endif
        portENTER_CRITICAL(&stateLock);
        if(command.generation==c.generation && published-stamp<motionTimeoutUs) {
          if(start) {
            session=++command.generation;
            command.armed=command.legs=true;
            command.mode=balance::Mode::Ride;
            memcpy(command.trim,legTrimDeg,sizeof(legTrimDeg));
            stopReason="running";
          }
          command.height=out.heightMm; command.roll=out.rollDeg;
          command.volts[0]=volts[0]; command.volts[1]=volts[1];
          command.updatedAt=command.voltageAt=published;
          command.sampleAt=stamp; command.imuReadUs=f.primaryReadUs;
          ++frames;
#ifdef S50_TRACE
          sent=true;
#endif
          agePeak=max(agePeak,published-stamp+f.primaryReadUs);
        }
        portEXIT_CRITICAL(&stateLock);
#ifdef S50_TRACE
        if(sent) trace50::push(session,frames,stamp,published,f,policy,s,ch,smooth,
                               logical,volts,assist.trim,correction,out);
#endif
      }
    }
  } else if(issue) sw.ready=false;
#ifdef S50_TRACE
  if(pos==length) trace50::drain();
  if(!c.armed && !trace50::pending() && !readCommand().armed)
#endif
  if(report.due(now) && pos==length) {
    const Command live=readCommand();
    portENTER_CRITICAL(&stateLock);
    const char* why=stopReason;
    portEXIT_CRITICAL(&stateLock);
    int n=snprintf(line,sizeof(line),
      "ride state=%s reason=%s EN=%d%d OE=%d rc=%d ch=%d,%d,%d,%d,%d cal=%u ready_ms=%lu "
      "zero=%.2f,%.2f pr=%.2f,%.2f rpm_rad_s=%.2f,%.2f actor=%.2f,%.2f,%.1f,%.1f "
      "frames=%lu session=%lu peak_us=%lu imu_err=%lu,%lu enc_err=%lu,%lu id3=%d "
      "foc=%lu,%lu lastQ=%.2f,%.2f peakQ=%.2f,%.2f pca=%lu legsLR=%.2f,%.2f faultPins=%d%d "
      "trim=%.2f addV=%.2f park_mm=%.1f peakPR=%.2f,%.2f level_ref=%s held=%lu pca_err=%lu "
      "g2_ref=%.4f cal_reset=%s acc2=%.3f,%.3f,%.3f gyro2=%.2f,%.2f,%.2f\n",
      issue?issue:live.armed?"RUN":sw.ready?"READY":"CH5_UP",why,
      digitalRead(drivePins[0].enable),digitalRead(drivePins[1].enable),digitalRead(v8::pcaOe),
      rcValid,channels[0],channels[1],channels[2],channels[3],ch5,cal.n,(unsigned long)(first/1000),
      cal.pitch/s3actor::rad,cal.roll/s3actor::rad,s.pitch/s3actor::rad,s.roll/s3actor::rad,
      s.right,s.left,out.rightV,out.leftV,out.heightMm,out.rollDeg,(unsigned long)frames,
      (unsigned long)session,(unsigned long)agePeak,(unsigned long)f.imuErrors[0],
      (unsigned long)f.imuErrors[1],(unsigned long)f.wheel[0].errors,(unsigned long)f.wheel[1].errors,f.imu3Id,
      (unsigned long)f.wheel[0].appliedSamples,(unsigned long)f.wheel[1].appliedSamples,
      f.wheel[0].lastQ,f.wheel[1].lastQ,f.wheel[0].peakQ,f.wheel[1].peakQ,
      (unsigned long)f.legWrites,f.legLeftMm,f.legRightMm,
      digitalRead(drivePins[0].fault),digitalRead(drivePins[1].fault),
      assist.trim,correction,(travel-assist.origin)*1000,peakPitch,peakRoll,levelStatus,
      (unsigned long)f.held,(unsigned long)f.legFailures,
      cal.done?cal.gravity:0.f,cal.lastReset,a.ax,a.ay,a.az,a.gx,a.gy,a.gz);
    length=n>0?min(size_t(n),sizeof(line)-1):0; pos=0;
  }
  const size_t chunk=min(length-pos,size_t(max(0,Serial.availableForWrite())));
  if(chunk) pos+=Serial.write((const uint8_t*)line+pos,chunk);
  ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(2));
}
