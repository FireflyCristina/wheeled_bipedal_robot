#pragma once
#include <math.h>
#include <stdint.h>
#include "v8_config.h"

namespace balance {
constexpr float trialStartDeg = 6.f;
enum class Mode { Trial, Boost, Recovery, Ride };
inline float driveLimit(Mode mode) {
  return mode==Mode::Ride || mode==Mode::Recovery ? 6.5f :
         mode==Mode::Boost ? 4.5f : v8::maxWheelVolts;
}
inline float wheelLimit(unsigned index) {
  return (index==0 ? 636.3f : 597.4f)*0.104719755f;
}
struct LowSpeedLimit {
  float seconds = 0;
  float apply(float dt,float voltage,float speed) {
    if (fabsf(speed)<2.f && fabsf(voltage)>v8::maxWheelVolts)
      seconds = fminf(.7f,seconds+dt);
    else seconds = fmaxf(0.f,seconds-dt*.25f);
    const float cap = 6.5f-3.5f*fminf(1.f,fmaxf(0.f,(seconds-.5f)/.2f));
    return copysignf(fminf(fabsf(voltage),cap),voltage);
  }
};
inline bool trialUpright(float relativePitch) {
  return fabsf(relativePitch) < trialStartDeg;
}
inline bool recoveryStart(float pitch) { return pitch > -17.f && pitch < 6.f; }
inline bool recoveryTravel(float pitch) { return pitch > -21.f && pitch < 8.f; }
// Measured MC7RE: CH4 left = 1800. Positive roll lowers the right side.
inline float rollStick(float ch4) { return -ch4; }
inline float clip(float x, float limit) { return fminf(limit, fmaxf(-limit, x)); }
inline float predictedPitch(float pitch,float rate,float leadSeconds) {
  return pitch + clip(rate*leadSeconds,1.5f);
}

// Project gravity and gyro onto the pitch plane as the chassis rolls.
struct PitchSample { float angle, rate; };
inline PitchSample pitchSample(float x, float y, float z, float gy, float gz) {
  const float norm = hypotf(y,z);
  const float angle = atan2f(x,copysignf(norm,z))*57.29577951f;
  const float rate = norm > 0.5f && z > 0 ? (y*gz-z*gy)/norm : -gy;
  return {v8::pitchSign*angle-v8::pitchTrimDeg, v8::pitchSign*rate};
}

// Call once per new SBUS frame. A stale high switch cannot start the robot.
struct Gate {
  int low = 0, high = 0, transition = 0;
  bool ready = false;
  bool frame(int value, bool eligible) {
    if (!eligible || value < 120 || value > 1900) { *this = {}; return false; }
    if (value < 400) {
      transition = 0;
      high = 0;
      if (low < 50) ++low;
      ready = low == 50;
    } else if (value > 1600 && ready) {
      if (++high == 5) { *this = {}; return true; }
    } else {
      low = high = 0;
      if (++transition > 70) *this = {};
    }
    return false;
  }
};

// Nose-down pitch is negative. All speeds and outputs here are forward-positive.
struct Controller {
  float trim = 0;
  float speed = 0, target = 0, tilt = 0, drive = 0, turn = 0;
  float height = v8::legHomeMm, roll = 0;
  void step(float dt, float forward, float steering, float measured, float pitch, float rate,
            float lift = 0, float leanRight = 0, float speedLimit = 5.f, Mode mode = Mode::Trial,
            float leadSeconds = 0.f, float pitchPScale = 1.f,
            bool learnStandBias = false, bool wheelsAgree = true) {
    dt = fminf(dt, 0.012f);
    const float margin = fminf(1.f, fmaxf(0.f, (14.f-fabsf(pitch-tilt))/8.f));
    target += clip(speedLimit*forward*margin - target, 8.f*dt);
    speed += dt/(0.06f + dt)*(measured - speed);
    const float error = speed-target;
    // Persistent signed wheel speed indicates a mismatch in neutral lean.
    const bool neutral = target == 0 && forward == 0 && steering == 0;
    if (learnStandBias) {
      if (neutral && wheelsAgree && fabsf(rate)<15 && fabsf(pitch-trim)<4 &&
          fabsf(error)<5 && fabsf(drive)<.75f*driveLimit(mode)) {
        const float drift = copysignf(fmaxf(0.f,fabsf(error)-.15f),error);
        trim = clip(trim + clip(.25f*drift,.5f)*dt,3.f);
      }
    } else if (neutral && fabsf(rate)<12 && fabsf(pitch)<4 && fabsf(error)<3 &&
               fabsf(drive)<v8::maxWheelVolts) {
      trim = clip(trim + v8::speedI*error*dt,1.f);
    }
    tilt = clip(v8::speedP*error + trim, 4.f);
    const float raw = (v8::pitchP*pitchPScale)*(tilt - predictedPitch(pitch,rate,leadSeconds)) - v8::pitchD*rate +
                      v8::speedFeed*target*margin;
    // Partial breakaway assist. Avoid a sign step around zero and taper out
    // once the wheels roll. Do not boost braking against existing motion.
    const float slow = fmaxf(0.f, 1.f-fabsf(measured)/3.f);
    const float assist = .8f * clip(raw/.85f,1.f) * slow *
                         fminf(1.f,fmaxf(0.f,1.f+raw*measured));
    const float limit = driveLimit(mode);
    drive = clip((raw + assist)*(mode==Mode::Trial ? 1.f : 1.5f), limit);
    // Preserve pitch authority at saturation.
    turn += clip(v8::turnVolts*steering*margin - turn, 2.f*dt);
    turn = clip(turn, fminf(v8::turnVolts*margin, limit - fabsf(drive)));
    const float travel = lift < 0 ? v8::legHomeMm-v8::legMinMm : v8::legMaxMm-v8::legHomeMm;
    const float wanted = v8::legHomeMm + travel*clip(lift,1.f);
    roll += clip(v8::legRollMaxDeg*clip(leanRight,1.f) - roll, 20.f*dt*margin);
    // Reserve travel for the shorter/longer leg even with lift at an endpoint.
    const float room = v8::legHalfTrackMm*sinf(fabsf(roll)*0.01745329252f);
    const float mean = fmaxf(v8::legMinMm+room, fminf(wanted,v8::legMaxMm-room));
    height += clip(mean-height, 30.f*dt*margin);
  }
};
}
