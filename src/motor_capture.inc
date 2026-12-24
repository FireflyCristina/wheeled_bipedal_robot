// Bench image only. One finite sweep per serial command, wheels suspended.
void motorCaptureLoop() {
  static uint32_t report=0;
  static int active=-1;
  static char line[10];
  static unsigned used=0;
#ifndef FORCE_CAPTURE
  constexpr uint32_t holdLimit=120000000u;
#endif
  receiveControls();
  const Feedback f=readFeedback();
  const Command c=readCommand();
  const uint32_t now=micros();
  const bool ready=serviceReady && rcValid && channels[4]>=120 && channels[4]<400 &&
      f.pcaReady && f.wheelsAligned && encodersFresh(f,now) &&
      now-f.imu[1].timestamp<motionTimeoutUs &&
      digitalRead(drivePins[0].fault) && digitalRead(drivePins[1].fault);
  const bool home=c.legs && c.benchHome && c.homeAt && !digitalRead(v8::pcaOe) &&
      f.legLeftMm==v8::legHomeMm && f.legRightMm==v8::legHomeMm;
#ifdef FORCE_CAPTURE
  const bool expired=false;
  const bool permit=ready && home;
#else
  const bool expired=now-c.homeAt>=holdLimit;
  const bool permit=ready && home && now-c.homeAt>=1000000u && !expired;
#endif
  if (c.legs && active<0) {
    portENTER_CRITICAL(&stateLock);
    if (!ready || (c.homeAt && (!home || expired)) ||
        (!c.homeAt && now-c.loadStarted>250000u)) disableOutputsLocked("home cancelled");
    else if (command.legs) command.updatedAt=now;
    portEXIT_CRITICAL(&stateLock);
  }
  if (active>=0) {
    const bool cancel=Serial.available()>0;
    portENTER_CRITICAL(&stateLock);
    if (command.aligning>=0) {
      if (!permit || now-command.loadStarted>6100000u || cancel)
        disableOutputsLocked("cancelled");
      else command.updatedAt=now;
    }
    const bool done=command.aligning<0;
    const char* reason=stopReason;
    portEXIT_CRITICAL(&stateLock);
    if (done) {
      Serial.printf("imu2 errors=%lu held=%lu code=%d us=%lu retries=%lu recovered=%lu\n",
           (unsigned long)f.imuErrors[1],(unsigned long)f.held,f.imuCode[1],
           (unsigned long)f.imuFailedUs[1],(unsigned long)f.loadRetries,(unsigned long)f.loadRecovered);
      Serial.printf("end %s EN=%d%d\n",reason,digitalRead(drivePins[0].enable),
                    digitalRead(drivePins[1].enable));
      active=-1;
      report=now-500000u;
    } else if (now-report>=5000 && Serial.availableForWrite()>=60) {
      report=now;
      const auto& w=f.wheel[active];
      Serial.printf("D,%lu,%.3f,%.2f,%.3f,%.2f,%lu\n",(unsigned long)w.encoderAt,
          w.lastQ,w.jogDeg,w.speed*v8::rawForwardSign[active]*w.direction,
          w.rawDeg,(unsigned long)w.errors);
    }
  } else {
    if (now-report>=500000) {
      report=now;
      Serial.printf("bench permit=%d ch5=%d EN=%d%d OE=%d zero=%.3f,%.3f err=%lu,%lu ready=%d home=%d writes=%lu\n",
          permit,channels[4],digitalRead(drivePins[0].enable),digitalRead(drivePins[1].enable),
          digitalRead(v8::pcaOe),f.wheel[0].electricalZero,f.wheel[1].electricalZero,
          (unsigned long)f.wheel[0].errors,(unsigned long)f.wheel[1].errors,ready,home,
          (unsigned long)f.legWrites);
    }
    while (Serial.available()) {
      const int ch=Serial.read();
      if (ch!='\n') {
        if (used<sizeof(line)) line[used++]=ch;
        continue;
      }
      if (used==4 && !memcmp(line,"stop",4)) {
        used=0;
        stopOutputs("manual stop");
        break;
      }
      if (used==4 && !memcmp(line,"home",4) && ready && !c.legs && digitalRead(v8::pcaOe)) {
        used=0;
        portENTER_CRITICAL(&stateLock);
        ++command.generation;
        command.legs=command.benchHome=true;
        command.homeAt=0;
        command.height=v8::legHomeMm;
        command.roll=0;
        memcpy(command.trim,v8::defaultLegTrimDeg,sizeof(command.trim));
        command.updatedAt=command.loadStarted=micros();
        portEXIT_CRITICAL(&stateLock);
        break;
      }
#ifdef FORCE_CAPTURE
      // "pullL+04" requests four quarter-volts. Never accept sweep commands.
      const bool format=used==8 && !memcmp(line,"pull",4) &&
          line[6]>='0' && line[6]<='2' && line[7]>='0' && line[7]<='9';
      const unsigned steps=format ? (line[6]-'0')*10+line[7]-'0' : 0;
      const bool valid=steps>=1 && steps<=26 &&
#else
      const bool valid=now-c.homeAt<=holdLimit-8000000u &&
          fabsf(f.wheel[0].speed)<=0.8f && fabsf(f.wheel[1].speed)<=0.8f &&
          used==6 && !memcmp(line,"run ",4) &&
#endif
          (line[4]=='L'||line[4]=='R') && (line[5]=='+'||line[5]=='-');
      used=0;
      if (!valid || !permit) {
        Serial.println("rejected");
        continue;
      }
      active=line[4]=='L' ? 1 : 0;
      portENTER_CRITICAL(&stateLock);
      if (!command.legs || !command.benchHome || !command.homeAt) {
        portEXIT_CRITICAL(&stateLock);
        active=-1;
        break;
      }
      ++command.generation;
      command.aligning=active;
      command.jog=true;
#ifdef FORCE_CAPTURE
      command.jogLimit=.25f*steps;
#endif
      command.reverseJog=line[5]=='-';
      command.updatedAt=command.loadStarted=micros();
      // Wait one report interval so the bus task can replace the previous
      // pulse's final travel and voltage before streaming this run.
      report=command.loadStarted;
      portEXIT_CRITICAL(&stateLock);
      Serial.printf("begin %c%c\n",line[4],line[5]);
      break;
    }
  }
  delay(1);
}
