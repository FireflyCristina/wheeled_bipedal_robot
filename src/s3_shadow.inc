// Included inside main.cpp's private namespace only in the shadow build.
// Neither the drive console nor remoteStart nor updateMotion is reachable.
struct ShadowCalibration {
  unsigned count=0;
  float mean[3]={},m2[3]={},ax=0,ay=0,az=0;
  float gravity[3]={},angle[2]={};
  uint32_t start=0;
  bool done=false;
  void add(const ImuSample& a, const WheelStatus (&wheel)[2], bool hand=false) {
    if(done) return;
    const float g=a.ax*a.ax+a.ay*a.ay+a.az*a.az;
    const float limit=hand?12.f:5.f;
    if(!isfinite(g) || g<.81f || g>1.21f || fabsf(a.gx)>limit || fabsf(a.gy)>limit || fabsf(a.gz)>limit) {
      *this={}; return;
    }
    if(!start) {
      start=a.timestamp; ax=a.ax; ay=a.ay; az=a.az;
      for(int i=0;i<2;i++) angle[i]=wheel[i].rawDeg;
      return;
    }
    for(int i=0;i<2;i++) {
      if(fabsf(remainderf(wheel[i].rawDeg-angle[i],360.f))>(hand?4.f:1.f)) { *this={}; return; }
    }
    if(fabsf(ax-a.ax)>.05f || fabsf(ay-a.ay)>.05f || fabsf(az-a.az)>.05f) {
      *this={}; return;
    }
    float rate[]={a.gx,a.gy,a.gz};
    float accel[]={a.ax,a.ay,a.az};
    ++count;
    for(int i=0;i<3;i++) {
      float delta=rate[i]-mean[i];
      mean[i]+=delta/count;
      m2[i]+=delta*(rate[i]-mean[i]);
      gravity[i]+=(accel[i]-gravity[i])/count;
    }
    if(count>=(hand?400u:500u) && a.timestamp-start>=2000000) {
      for(float v:m2) if(v/(count-1)>(hand?6.25f:.09f)) { *this={}; return; }
      if(hand && (gravity[2]<.93f || fabsf(gravity[0])>.26f || fabsf(gravity[1])>.17f ||
          fabsf(mean[0])>.6f || fabsf(mean[1])>.6f || fabsf(mean[2])>.6f)) { *this={}; return; }
      done=true;
    }
  }
};

void shadowLoop() {
  static ShadowCalibration cal,reference;
  static uint32_t levelStart=0;
  static bool leveling=false,leveled=false;
  static float zeroPitch=0,zeroRoll=0;
  static char commandBuf[8];
  static unsigned used=0;
  static s3actor::Controller model;
  static s3actor::Sample input{};
  static s3actor::Output output{};
  static LegMotion legs;
  static Periodic report{micros()+1000000,1000000};
  static uint32_t devicesUs=0,calUs=0,firstUs=0,previousSamples=0,previousMissed=0;
  static uint32_t ageWindow=0,peakRead=0,peakWait=0,peakCompute=0;
  static uint32_t stamp=0,skipped=0,runs=0,usSum=0,usMax=0,ageMax=0,errors=0;
  static bool checked=false,ok=false,haveAngle=false,live=false;
  static float error=0,previousAngle[2]={},travel=0;
  static char line[640];
  static size_t pos=0,length=0;
  if(!checked) {
    float y[4];
    uint16_t ticks[4];
    ok=s3actor::infer(s3weights::probe,y) && legPulses(v8::legHomeMm,0,ticks)
       && legPulses(v8::legMinMm,0,ticks) && legPulses(v8::legMaxMm,0,ticks);
    if(ok) for(int i=0;i<4;i++) error=fmaxf(error,fabsf(y[i]-s3weights::expected[i]));
    ok=ok && error<.0001f;
    checked=true;
  }
  receiveControls();
  for(int i=0;i<16 && Serial.available();i++) {
    const char c=Serial.read();
    if(c=='\n') {
      if(used==5 && !memcmp(commandBuf,"level",5) && cal.done) {
        leveling=true; reference={}; levelStart=micros();
      }
      used=0;
    } else if(c!='\r' && used<sizeof(commandBuf)) commandBuf[used++]=c;
  }
  const Feedback f=readFeedback();
  const auto& a=f.imu[1];
  const uint32_t now=micros();
  if(leveling && now-levelStart>12000000) leveling=false;
  const bool fresh=serviceReady && a.timestamp && now-a.timestamp<10000 && encodersFresh(f,now);
  const bool newFrame=fresh && stamp!=a.timestamp;
  if(fresh && f.pcaReady && !devicesUs) devicesUs=now-shadowStart;
  if(newFrame) {
    const float dt=(a.timestamp-stamp)*1e-6f;
    const bool init=!stamp || dt>.012f;
    stamp=a.timestamp;
    if(init && !cal.done) cal={};
    cal.add(a,f.wheel);
    if(cal.done && !calUs) {
      calUs=now-shadowStart;
      shadowCalibrated.store(true);
    }
    if(leveling) {
      if(init) reference={};
      ImuSample corrected=a;
      corrected.gx-=cal.mean[0]; corrected.gy-=cal.mean[1]; corrected.gz-=cal.mean[2];
      reference.add(corrected,f.wheel,true);
    }
    if(leveling && reference.done) {
      const auto& g=reference.gravity;
      zeroPitch=atan2f(g[0],hypotf(g[1],g[2]));
      zeroRoll=atan2f(g[1],g[2]);
      leveling=false; leveled=true;
      input.pitch=input.roll=0;
    }
    const float pitchG=atan2f(a.ax,hypotf(a.ay,a.az)),rollG=atan2f(a.ay,a.az);
    input.pitchRate=-(a.gy-cal.mean[1])*s3actor::rad;
    input.rollRate=(a.gx-cal.mean[0])*s3actor::rad;
    input.yawRate=-(a.gz-cal.mean[2])*s3actor::rad;
    const float tau=fabsf(a.ax*a.ax+a.ay*a.ay+a.az*a.az-1.f)>.12f?1.2f:.35f;
    const float k=init?1.f:dt/(dt+tau);
    input.pitch=(1-k)*(input.pitch+dt*input.pitchRate)+k*(pitchG-zeroPitch);
    input.roll=(1-k)*(input.roll+dt*input.rollRate)+k*(rollG-zeroRoll);
  }
  const bool inhibited=!digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable)
                       && digitalRead(v8::pcaOe);
  const char* wait=!inhibited?"outputs":!serviceReady?"scheduler":!ok?"probe":
    !f.pcaReady?"pca":!encodersFresh(f,now)?"encoder":!fresh?"imu2":!cal.done?"still":leveling?"level":"none";
  if(newFrame || !fresh || !inhibited) {
    const bool wasLive=live;
    live=rcValid;
    if(firstUs) {
      skipped+=f.primaryMissed-previousMissed;
      if(f.primarySamples!=previousSamples) skipped+=f.primarySamples-previousSamples-1;
    }
    previousMissed=f.primaryMissed;
    previousSamples=f.primarySamples;
    if(!inhibited || !fresh || !ok || !cal.done || leveling || !f.pcaReady || wasLive!=live) {
      model.reset(); legs={}; output={}; haveAngle=false; travel=0;
    } else {
      for(int i=0;i<2;i++) {
        const float raw=f.wheel[i].rawDeg;
        if(haveAngle) travel+=remainderf(raw-previousAngle[i],360.f)*s3actor::rad*.01575f*v8::rawForwardSign[i];
        previousAngle[i]=raw;
      }
      haveAngle=true;
      input.travel=travel;
      input.right=f.wheel[0].speed*v8::rawForwardSign[0]*(f.wheel[0].aligned?f.wheel[0].direction:1);
      input.left=f.wheel[1].speed*v8::rawForwardSign[1]*(f.wheel[1].aligned?f.wheel[1].direction:1);
      input.heightLeft=.001f*legs.left.position;
      input.heightRight=.001f*legs.right.position;
      int ch[4];
      for(int i=0;i<4;i++) ch[i]=live?channels[i]:1000;
      const uint32_t start=micros();
      bool valid=s3actor::targets(ch,input) && model.step(input,output);
      const uint32_t elapsed=micros()-start;
      if(valid && !model.phase) {
        uint16_t pulses[4];
        valid=legs.advance(output.heightMm,output.rollDeg,pulses);
      }
      if(!valid) { ++errors; model.reset(); output={}; legs={}; }
      else if(!firstUs) firstUs=micros()-shadowStart;
      usSum+=elapsed;
      usMax=max(usMax,elapsed);
      const uint32_t compute=micros()-start;
      const uint32_t age=f.primaryReadUs+(start-stamp)+compute;
      ageWindow=max(ageWindow,age);
      if(age>ageMax) {
        ageMax=age; peakRead=f.primaryReadUs; peakWait=start-stamp; peakCompute=compute;
      }
      ++runs;
    }
  }
  if(report.due(now) && pos==length) {
    int n=snprintf(line,sizeof(line),
      "shadow NN=%d err=%.7f EN=%d%d OE=%d FLTpin=%d%d imu=%d%d id3=%d mag=%02x,%02x pca=%d "
      "cal=%u bias=%.3f,%.3f,%.3f pr=%.2f,%.2f wheel=%.2f,%.2f rc=%d ch=%d,%d,%d,%d,%d "
      "runs=%lu avg_us=%.1f max_us=%lu age_us=%lu skip=%lu invalid=%lu imu_err=%lu,%lu enc_err=%lu,%lu "
      "candidate=%.2f,%.2f,%.1f,%.1f wait=%s boot_us=%lu,%lu,%lu aligned=%d imu3=%d level=%d zero=%.2f,%.2f pads=%d,%d,%d,%d,%d,%d "
      "window_us=%lu peak_us=%lu,%lu,%lu\n",
      ok,error,digitalRead(drivePins[0].enable),digitalRead(drivePins[1].enable),digitalRead(v8::pcaOe),
      digitalRead(drivePins[0].fault),digitalRead(drivePins[1].fault),
      f.imu[0].timestamp && now-f.imu[0].timestamp<40000,a.timestamp && now-a.timestamp<10000,f.imu3Id,
      f.wheel[0].initialMagnet,f.wheel[1].initialMagnet,f.pcaReady,cal.count,cal.mean[0],cal.mean[1],cal.mean[2],
      input.pitch/s3actor::rad,input.roll/s3actor::rad,input.right,input.left,rcValid,channels[0],channels[1],
      channels[2],channels[3],channels[4],(unsigned long)runs,runs?float(usSum)/runs:0.f,
      (unsigned long)usMax,(unsigned long)ageMax,(unsigned long)skipped,(unsigned long)errors,
      (unsigned long)f.imuErrors[0],(unsigned long)f.imuErrors[1],(unsigned long)f.wheel[0].errors,
      (unsigned long)f.wheel[1].errors,output.rightV,output.leftV,output.heightMm,output.rollDeg,
      wait,(unsigned long)devicesUs,(unsigned long)calUs,(unsigned long)firstUs,f.wheelsAligned,
      f.imu[2].timestamp && now-f.imu[2].timestamp<40000,leveling?-1:int(leveled),
      zeroPitch/s3actor::rad,zeroRoll/s3actor::rad,
      padDuty[0],padDuty[1],padDuty[2],padDuty[3],padDuty[4],padDuty[5],
      (unsigned long)ageWindow,(unsigned long)peakRead,(unsigned long)peakWait,(unsigned long)peakCompute);
    length=n>0?min(size_t(n),sizeof(line)-1):0;
    pos=0; runs=usSum=ageWindow=0;
  }
  const size_t chunk=min(length-pos,size_t(max(0,Serial.availableForWrite())));
  if(chunk) pos+=Serial.write((const uint8_t*)line+pos,chunk);
  // Wake on primary publication. Timeout keeps UART and diagnostics alive on faults.
  ulTaskNotifyTake(pdTRUE,pdMS_TO_TICKS(2));
}
