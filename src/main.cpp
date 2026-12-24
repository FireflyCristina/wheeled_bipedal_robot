#include <Arduino.h>
#include <esp_timer.h>
#include <hal/gpio_ll.h>
#include "sbus.h"
#include "v8_config.h"
#include "v8_devices.h"
#include "v8_legs.h"
#include "imu_guard.h"
#include "balance.h"
#include "wheel_bench.h"
#include <nvs.h>
#define S3_POLICY
#ifdef S3_POLICY
#ifdef RIDE_104
#include "policy_104.h"
#ifdef ASSIST_107R2
#include "assist_107r2.h"
#elif defined(ASSIST_107R1)
#include "assist_107.h"
#endif
namespace s3actor {constexpr unsigned periodUs=5000;}
#else
#include "s3_actor.h"
#endif
#ifdef S3_CASCADE_ENCODER
#include "policy_encoder.h"
#endif
#include "ride_start.h"
#include "adaptive_balance.h"
#include "ride_recovery.h"
#include <atomic>
static std::atomic<bool> shadowCalibrated{false};
static uint32_t shadowStart;
static TaskHandle_t policyTask;
#endif

// Only called by the private I2C master object, never by other FreeRTOS users.
// The driver still handles its own timeout, FSM reset, and lock cleanup.
static_assert(configTICK_RATE_HZ == 1000, "Review I2C event deadline");
extern "C" BaseType_t robotI2cReceive(QueueHandle_t queue, void* event, TickType_t ticks) {
  return xQueueReceive(queue, event, ticks > 2 ? 2 : ticks);
}

namespace {
struct Profile {
  uint32_t version;
  float zero[2], level;
  int direction[2], channel;
};
constexpr uint32_t profileVersion = 0x09120701;
Profile bootProfile{};
bool profileIO(Profile& p, bool write) {
  nvs_handle_t h;
  if (nvs_open("wheel9", write ? NVS_READWRITE : NVS_READONLY, &h) != ESP_OK) return false;
  size_t size = sizeof(p);
  const bool ok = write ? (nvs_set_blob(h,"drive",&p,size) == ESP_OK && nvs_commit(h) == ESP_OK)
                        : (nvs_get_blob(h,"drive",&p,&size) == ESP_OK && size == sizeof(p));
  nvs_close(h);
  return ok;
}
bool validProfile(const Profile& p) {
  if (p.version != profileVersion || p.channel < 5 || p.channel > 16 ||
      !isfinite(p.level) || fabsf(p.level) > 10) return false;
  for (unsigned i=0; i<2; ++i)
    if ((p.direction[i] != 1 && p.direction[i] != -1) ||
        !(p.zero[i] >= 0 && p.zero[i] <= TWO_PI)) return false;
  return true;
}
int runChannel = 0;
float level = 0;
float speedLimit = 5.f;
balance::Controller controller;
balance::LowSpeedLimit lowSpeed[2];
bool trial = false, leveled = false;
bool trialBoost = false;
bool trialRecovery = false;
bool trialStand = false;
int64_t balanceStartedUs = 0, balanceElapsedUs = 0;
float balancePeakPitch = 0;
uint32_t trialAt = 0, trialGeneration = 0, armedAt = 0;
struct TracePoint { uint32_t us; float angle, rate, right, left, tilt, drive, trim; };
constexpr unsigned traceSize = 800;
TracePoint history[traceSize];
uint32_t recorded = 0, dumpIndex = 0, dumpEnd = 0;
uint32_t maxFormatUs = 0, maxStepGapUs = 0, lastStepAt = 0, skippedAtArm = 0, balanceSkips = 0;
float trialLeadSeconds = 0;
float standPitchPScale = 1;
float lastPitchPScale = 1;
struct LatencyPeak {
  uint32_t imuRead, dispatch, attitude, control;
} latencyPeak{};
balance::Gate gate;
bool heightLive = false;

struct WheelStatus {
#if defined(S50_TRACE) || defined(TRACE_104)
  uint32_t tracedSample=0, tracedAt=0;
#endif
  float lastQ=0, peakQ=0;
  bench::Results spin;
  float speed, rawDeg, peakDeg, spanDeg;
#ifdef S3_CASCADE_ENCODER
  float policySpeed=0.f;
#endif
  int direction;
  uint32_t reads, longestUs;
  int encoderError, initialMagnet;
  float sweep, residual, electricalZero, jogDeg, onsetVolts;
  uint32_t encoderAt, cycles, missed, maxGap, errors, maxApply, maxPwmWait, maxReadToApply, appliedSamples;
  bool ready, aligned;
};

struct Feedback {
  uint32_t legWrites=0, legFailures=0;
  float legLeftMm=v8::legHomeMm, legRightMm=v8::legHomeMm;
  uint32_t busAHz;
  WheelStatus wheel[2];
  ImuSample imu[3];
  uint32_t primarySamples, primaryMissed, imuErrors[3], maxImuUs[3];
  uint32_t primaryReadUs;
  bool pcaReady, wheelsAligned;
  uint8_t jogMask;
  uint32_t recoveries[2];
  int imu3Id;
  uint32_t held = 0, checks3 = 0;
  bool primaryMissing = false;
  int imuCode[3];
  uint32_t imuFailedUs[3];
  uint32_t auxReads, auxFailures, auxMaxUs, auxRetries, auxRecovered;
  uint32_t loadRetries, loadRecovered;
  struct BusProbe {
    uint32_t reads, firstErrors, failed, maxUs;
  } probe[2];
  BusProbe extraB;
  int extraCode;
  uint8_t extraBytes, shiftUs, staleBus, lineLevels;
};

// Wheel indices are 0/1. This mode uses both drivers with no rotating field.
constexpr int dualLoad = 2;
constexpr uint32_t loadDurationUs = 20200000;
struct Command {
  balance::Mode mode = balance::Mode::Trial;
  unsigned stages = 0;
  bool lead = false;
  uint32_t loadStarted = 0;
  uint32_t pendingAHz;
  bool check3 = false;
  bool starting = false;
  bool benchHome = false;
  uint32_t homeAt = 0;
  uint8_t extraBytes = 0, shiftUs = 0;
  bool armed, legs, jog, probe, reverseJog, rampJog, observeAux;
  float alignmentVolts = v8::alignVolts;
  float jogLimit = v8::maxWheelVolts;
  int aligning = -1;
  uint32_t updatedAt, sampleAt, imuReadUs, voltageAt, generation;
  float volts[2];
  float height, roll, trim[4];
#ifdef RIDE_104
  float left104, right104;
  uint32_t legFrame104;
#endif
};

// Control and telemetry order: right (bus A), left (bus B).
// Board connector numbering stays unchanged in v8_config.h.
constexpr v8::WheelPins drivePins[] = {v8::wheels[1], v8::wheels[0]};

struct Wheel {
  Wheel(unsigned index, TwoWire& wire)
      : index(index), bus(wire), encoder(wire), motor(v8::polePairs),
        driver(drivePins[index].in1, drivePins[index].in2, drivePins[index].in3) {}

  unsigned index;
  TwoWire& bus;
  WheelEncoder encoder;
  BLDCMotor motor;
  BLDCDriver3PWM driver;
};

Wheel wheels[] = {{0, Wire}, {1, Wire1}};
Feedback feedback{};
Command command{};
portMUX_TYPE stateLock = portMUX_INITIALIZER_UNLOCKED;
TaskHandle_t workers[2]{};
esp_timer_handle_t focClock;
bfs::SbusRx receiver(&Serial2);
const char* stopReason = "boot";
bool serviceReady = false;

#ifdef RIDE_104
// Latch the first stop under stateLock. No flash writes in the motor tasks.
struct RideTrip {
  uint32_t session=0, ageA=0, ageB=0, ageImu=0, ageCmd=0;
  int ch[5]={};
  float pitch=0,roll=0,left=0,right=0,qR=0,qL=0,omegaR=0,omegaL=0,goal=0;
  char reason[48]={};
};
RideTrip rideLive{},rideTrip{};
bool tripPending=false;
#endif
constexpr uint32_t rcTimeoutUs = 100000;
constexpr uint32_t motionTimeoutUs = 12000;
uint32_t commandDeadline(const Command& c) {
  if (c.armed && c.mode==balance::Mode::Ride) return ride::recoveryUs;
  return c.stages && c.aligning>=0 && c.aligning<2 && !c.armed && c.benchHome ?
         24000u : motionTimeoutUs;
}
constexpr uint32_t imuRetryBudgetUs = 3000;
#ifdef RIDE_104
constexpr uint32_t focTimeoutUs = ride::focWatchdogUs;
#else
constexpr uint32_t focTimeoutUs = 3000;
#endif
inline bool wheelStale(uint32_t now,uint32_t at) {
#ifdef RIDE_104
  return ride::focExpired(now,at);
#else
  return now-at>focTimeoutUs;
#endif
}
constexpr float fallAngle = 30;
constexpr float armAngle = 8;
constexpr unsigned zeroSamples = 200;

struct Periodic {
  uint32_t next, period;

  bool due(uint32_t now, uint32_t* missed = nullptr) {
    const int32_t late = now - next;
    if (late < 0) return false;
    const uint32_t skipped = uint32_t(late) / period;
    next += (skipped + 1) * period;
    if (missed) *missed += skipped;
    return true;
  }
};

void disableOutputsLocked(const char* reason) {
#ifdef RIDE_104
  const bool wasRiding=command.armed && command.mode==balance::Mode::Ride;
#endif
  const bool active=command.armed || command.legs || command.aligning>=0 || command.starting;
  command.starting = false;
  command.benchHome = false;
  command.homeAt = 0;
  command.extraBytes = command.shiftUs = 0;
  command.armed = false;
  command.mode = balance::Mode::Trial;
  command.legs = false;
  command.aligning = -1;
  ++command.generation;
  digitalWrite(drivePins[0].enable, LOW);
  digitalWrite(drivePins[1].enable, LOW);
  digitalWrite(v8::pcaOe, HIGH);
#ifdef RIDE_104
  if(wasRiding && strcmp(reason,"CH5")) {
    const uint32_t us=micros();
    rideTrip=rideLive;
    rideTrip.ageA=us-feedback.wheel[0].encoderAt;
    rideTrip.ageB=us-feedback.wheel[1].encoderAt;
    rideTrip.ageImu=us-feedback.imu[1].timestamp;
    rideTrip.ageCmd=us-command.updatedAt;
    rideTrip.qR=feedback.wheel[0].lastQ; rideTrip.qL=feedback.wheel[1].lastQ;
    rideTrip.left=feedback.legLeftMm; rideTrip.right=feedback.legRightMm;
    strncpy(rideTrip.reason,reason,sizeof(rideTrip.reason)-1);
    tripPending=true;
  }
#endif
  if (active || !strcmp(stopReason,"boot")) stopReason = reason;
}

void stopOutputs(const char* reason) {
  portENTER_CRITICAL(&stateLock);
  disableOutputsLocked(reason);
  portEXIT_CRITICAL(&stateLock);
}

Command readCommand() {
  portENTER_CRITICAL(&stateLock);
  const Command copy = command;
  portEXIT_CRITICAL(&stateLock);
  return copy;
}

Feedback readFeedback() {
  portENTER_CRITICAL(&stateLock);
  const Feedback copy = feedback;
  portEXIT_CRITICAL(&stateLock);
  return copy;
}

bool enableWheel(unsigned i, int alignment, uint32_t generation) {
  portENTER_CRITICAL(&stateLock);
  const bool requested = alignment >= 0 ? command.aligning == alignment :
                         command.armed && command.generation == generation;
  const bool allowed = requested && command.generation == generation &&
                       digitalRead(drivePins[i].fault) == HIGH;
  if (allowed) digitalWrite(drivePins[i].enable, HIGH);
  portEXIT_CRITICAL(&stateLock);
  return allowed;
}

struct WheelTest {
  bench::Fit up, down;
  bench::Meter meter;
  bool fitted = false;
  uint32_t generation = 0;
  uint32_t started = 0;
  float initial = 0, start = 0, mid = 0, negative = 0, positive = 0;
  float backFirst = 0, backLast = 0;
  bool active = false;
};

void spinWheel(Wheel& w, WheelStatus& status, WheelTest& t, const Command& request,
               uint32_t now, uint32_t ms, float angle) {
  const int sign = v8::rawForwardSign[w.index];
  if (ms < 5200) {
    if (fabsf(angle-t.initial)>2.f || fabsf(status.speed)>8.f) {
      stopOutputs("spin tracking fault");
      return;
    }
    const float turns = ms<400 ? 0 : ms<1150 ? -(ms-400.f)/750 :
                        ms<2650 ? (ms-1900.f)/750 : ms<4150 ? (3400.f-ms)/750 :
                        ms<4900 ? (ms-4900.f)/750 : 0;
    const float field = TWO_PI*turns;
    if (ms>=1525 && ms<2275) t.up.add(angle,field,v8::polePairs);
    if (ms>=3025 && ms<3775) t.down.add(angle,field,v8::polePairs);
    w.motor.setPhaseVoltage(5.5f*fminf(1.f,ms/300.f),0,_3PI_2+field);
    return;
  }
  if (!t.fitted) {
    status.sweep = (t.up.last-t.up.first)*RAD_TO_DEG;
    status.residual = (t.down.first-t.down.last)*RAD_TO_DEG;
    status.spanDeg = remainderf(atan2f(t.down.y,t.down.x)-atan2f(t.up.y,t.up.x),TWO_PI)*RAD_TO_DEG;
    if (!bench::estimate(t.up,t.down,v8::polePairs,status.electricalZero) ||
        fabsf(status.speed)>2 || !w.encoder.magnetOk()) {
      stopOutputs("spin phase invalid");
      return;
    }
    t.fitted = true;
    // fitpair uses the same validated bidirectional sweep without a speed run.
    if (request.stages == 1) {
      digitalWrite(drivePins[w.index].enable, LOW);
      w.motor.disable();
      t.active = false;
      w.motor.sensor_direction = Direction::CW;
      w.motor.zero_electric_angle = status.electricalZero;
      status.direction = 1;
      status.aligned = true;
      portENTER_CRITICAL(&stateLock);
      if (command.generation == t.generation && command.aligning == int(w.index)) {
        command.aligning = w.index == 0 ? 1 : -1;
        feedback.wheelsAligned = w.index == 1;
        stopReason = w.index == 0 ? "fit left" : "pair fitted";
      }
      portEXIT_CRITICAL(&stateLock);
      return;
    }
  }
  const unsigned elapsed = ms-5200, stage = 1+elapsed/bench::stageMs;
  auto& result = status.spin;
  result.complete = stage-1;
  if (stage>=request.stages) {
    digitalWrite(drivePins[w.index].enable, LOW);
    w.motor.disable();
    t.active = false;
    portENTER_CRITICAL(&stateLock);
    if (command.generation == t.generation && command.aligning == int(w.index)) {
      command.aligning = -1;
      stopReason = "spin complete";
    }
    portEXIT_CRITICAL(&stateLock);
    return;
  }
  const unsigned within = elapsed%bench::stageMs;
  const float before = stage>1 ? bench::levels[stage-1] : 0.f;
  result.volts = request.lead ? 6.7f*fminf(1.f,elapsed/1400.f) :
                 before+(bench::levels[stage]-before)*fminf(1.f,within/300.f);
  if (!t.meter.feed(now,sign*angle,stage,within,result) ||
      fabsf(status.speed)>bench::rpmLimit*TWO_PI/60.f) {
    stopOutputs(t.meter.prev <= -35 ? "spin reverse" :
                t.meter.prev >= bench::rpmLimit || fabsf(status.speed)>bench::rpmLimit*TWO_PI/60.f ?
                "spin overspeed" : "spin low speed");
    return;
  }
  // The owning bus has already sampled the absolute encoder this cycle.
  // Compare sensor-to-PWM delay compensation at constant voltage, ending
  // back at zero delay. The measured rpm is already forward-positive.
  const float lag = !request.lead ? 0.f : stage==2 ? .0004f : stage==3 ? .0008f : 0.f;
  const float ahead = balance::clip(t.meter.prev*TWO_PI/60.f*v8::polePairs*lag,0.30f);
  const float phase = w.encoder.getMechanicalAngle()*v8::polePairs-status.electricalZero + sign*ahead;
  w.motor.setPhaseVoltage(sign*result.volts,0,phase);
}

// Run on the owning I2C task. Keep encoder/IMU sampling and the stop path live.
void testWheel(Wheel& w, WheelStatus& status, WheelTest& test, const Command& request,
               uint32_t now, bool fresh) {
  const unsigned i = w.index;
  const bool loading = request.aligning == dualLoad;
  if (!loading && request.aligning != int(i)) {
    if (test.active) {
      digitalWrite(drivePins[i].enable, LOW);
      w.motor.disable();
      test.active = false;
    }
    return;
  }
  if (!fresh || !status.ready || !w.encoder.healthy ||
      digitalRead(drivePins[i].fault) == LOW) {
    stopOutputs("wheel test: sensor, driver or timing");
    return;
  }
  const float angle = w.encoder.getAngle();
  if (!test.active) {
    if (!w.encoder.magnetOk() || (request.jog && !status.aligned)) {
      stopOutputs("wheel test: magnet or alignment");
      return;
    }
    test.generation = request.generation;
    test.initial = angle;
    test.started = now;
    if (request.stages) {
      test.up = {}; test.down = {}; test.meter = {}; test.fitted = false;
      status.spin = {};
    }
    if (request.jog) status.onsetVolts = status.jogDeg = 0;
    if (!request.jog) {
      status.aligned = false;
      status.direction = 0;
      status.sweep = status.residual = status.spanDeg = 0;
    }
    w.motor.enable();
    w.motor.voltage.q = w.motor.voltage.d = 0;
    if (!enableWheel(i, request.aligning, request.generation)) {
      w.motor.disable();
      stopOutputs("wheel test cancelled");
      return;
    }
    test.active = true;
  }
  if (test.generation != request.generation) {
    stopOutputs("stale wheel test");
    test.active = false;
    w.motor.disable();
    return;
  }
  const uint32_t ms = (now - test.started) / 1000;
#ifdef MOTOR_CAPTURE
  if (request.jog) {
    const int direction = request.reverseJog ? -1 : 1;
    const int sign = v8::rawForwardSign[i];
    const float travel = sign * (angle - test.initial);
    if (!request.benchHome || !request.homeAt || digitalRead(v8::pcaOe)) {
      stopOutputs("home lost");
      return;
    }
#ifdef FORCE_CAPTURE
    // Log take-up displacement without treating tape stretch as a stop.
    if (!(request.jogLimit>=.25f && request.jogLimit<=balance::driveLimit(balance::Mode::Ride))) {
      stopOutputs("force voltage");
      return;
    }
    constexpr unsigned rampMs=250;
    const unsigned duration=rampMs+5100+150;
#else
    if (direction*travel < -0.12f || fabsf(status.speed)>55.f) {
      stopOutputs("direction/speed");
      return;
    }
    const unsigned duration=6000;
#endif
    if (ms>=duration) {
      digitalWrite(drivePins[i].enable, LOW);
      w.motor.disable();
      test.active=false;
      portENTER_CRITICAL(&stateLock);
      if (command.generation==test.generation && command.aligning==int(i)) {
        command.aligning=-1;
        command.jog=false;
        stopReason="complete";
      }
      portEXIT_CRITICAL(&stateLock);
      return;
    }
#ifdef FORCE_CAPTURE
    const float u=request.jogLimit*fminf(1.f,fminf(float(ms)/rampMs,(duration-ms)/150.f));
    w.motor.voltage_limit=request.jogLimit;
#else
    // 0->3 V in 2 s, hold 1 s, 4 V for 1 s, then 2 s ramp down.
    float u = ms<2000 ? .0015f*ms : ms<3000 ? 3.f : ms<4000 ? 4.f : .002f*(6000-ms);
    w.motor.voltage_limit=4.f;
#endif
    w.motor.move(direction*sign*status.direction*u);
    w.motor.loopFOC();
    status.lastQ=w.motor.voltage.q;
    status.jogDeg=travel*RAD_TO_DEG;
    if (!w.encoder.healthy) stopOutputs("encoder error");
    return;
  }
#endif
  if (request.stages) {
    spinWheel(w,status,test,request,now,ms,angle);
    return;
  }
  if (loading) {
    if (fabsf(angle - test.initial) > PI / 4 || fabsf(status.speed) > 6.f) {
      stopOutputs("load movement limit");
      return;
    }
    // Static vector, no velocity or torque servo. No alignment required.
    w.motor.setPhaseVoltage(min(2.f, ms * 0.01f), 0, _3PI_2);
    return;
  }
  if (request.jog) {
    status.jogDeg = v8::rawForwardSign[i] * (angle - test.initial) * RAD_TO_DEG;
    const int sign = request.reverseJog ? -1 : 1;
    const float volts = request.rampJog ? min(request.jogLimit, 0.35f + (request.jogLimit - 0.35f) * (ms / 200.f)) : 0.35f;
    if (status.onsetVolts == 0 && fabsf(status.jogDeg) >= 1.f) status.onsetVolts = volts;
    if (ms < 300 && sign * status.jogDeg > -2 && fabsf(status.jogDeg) < 40 && fabsf(status.speed) < 6) {
      // Only move() limits the requested q voltage. Restore before reading the bus.
      const float runLimit = w.motor.voltage_limit;
      w.motor.voltage_limit = request.jogLimit;
      w.motor.move(volts * sign * v8::rawForwardSign[i] * status.direction);
      w.motor.voltage_limit = runLimit;
      w.motor.loopFOC();
      if (!w.encoder.healthy) stopOutputs("jog encoder error");
      return;
    }
  } else {
    if (fabsf(angle - test.initial) > 2.0f) {
      stopOutputs("alignment excessive travel");
      return;
    }
    if (request.alignmentVolts == 4.f) {
      // 0 -> -1 -> +1 -> 0 electrical turns. Compare two same-direction
      // crossings one turn apart, away from the reversal points.
      if (ms < 500) test.start = angle;
      else status.sweep = (angle - test.start) * RAD_TO_DEG;
      if (ms >= 1500 && ms < 1700) test.negative = angle;
      if (ms >= 500 && ms <= 1000) test.backFirst = angle;
      if (ms >= 3900 && ms <= 4400) test.backLast = angle;
      if (ms >= 1700 && ms <= 2200) test.mid = angle;
      if (ms >= 2200 && ms <= 3200) test.positive = angle;
      if (ms >= 3700 && ms < 3900)
        status.spanDeg = (angle - test.negative) * RAD_TO_DEG;
      if (ms < 5200) {
        const float turns = ms < 500 ? 0.f : ms < 1500 ? -float(ms-500)/1000 :
                            ms < 1700 ? -1.f : ms < 3700 ? float(ms-1700)/1000 - 1.f :
                            ms < 3900 ? 1.f : ms < 4900 ? float(4900-ms)/1000 : 0.f;
        w.motor.setPhaseVoltage(request.alignmentVolts, 0, _3PI_2 + TWO_PI * turns);
        return;
      }
    } else {
      // Lock rotor, advance one electrical turn, hold, reverse and verify return.
      const uint32_t ramp = request.alignmentVolts > 1.f ? 1400 : 850;
      const uint32_t outward = 500 + ramp;
      const uint32_t reverse = outward + 250;
      const uint32_t home = reverse + ramp;
      if (ms < 500) test.start = angle;
      if (ms >= 500) status.sweep = (angle - test.start) * RAD_TO_DEG;
      if (ms >= outward && ms < reverse) test.mid = angle;
      if (ms < home + 350) {
        const float turn = ms < 500 ? 0.f : ms < outward ? float(ms - 500) / ramp :
                           ms < reverse ? 1.f : ms < home ? float(home - ms) / ramp : 0.f;
        w.motor.setPhaseVoltage(request.alignmentVolts, 0, _3PI_2 + TWO_PI * turn);
        return;
      }
    }
  }
  digitalWrite(drivePins[i].enable, LOW);
  w.motor.disable();
  test.active = false;
  bool ok = w.encoder.magnetOk() && digitalRead(drivePins[i].fault) == HIGH;
  if (!request.jog) {
    const bool dual = request.alignmentVolts == 4.f;
    const float delta = dual ? test.positive - test.mid : test.mid - test.start;
    if (dual) {
      // At 1000/4400 ms the field passes -0.5/+0.5 turns in reverse.
      // Bound both one-turn errors and reject a cycle slip or excessive lag.
      const float back = test.backLast - test.backFirst;
      const float span = status.spanDeg * DEG_TO_RAD;
      const float lag = 0.5f*(test.backLast+test.backFirst-test.mid-test.positive);
      ok = ok && span*delta > 0 && back*delta > 0 &&
           fabsf(fabsf(back)*v8::polePairs-TWO_PI) < 0.5f &&
           fabsf(lag)*v8::polePairs < 1.55f &&
           fabsf(fabsf(span+lag)*v8::polePairs-2*TWO_PI) < 1.f;
    }
    status.sweep = delta * RAD_TO_DEG;
    status.residual = (angle - test.start) * RAD_TO_DEG;
    ok = ok && fabsf(fabsf(delta) * v8::polePairs - TWO_PI) < 0.5f &&
         fabsf(status.residual) < 3.f;
    if (ok) {
      w.motor.sensor_direction = delta > 0 ? Direction::CW : Direction::CCW;
      w.motor.zero_electric_angle = 0;
      status.electricalZero = w.motor.zero_electric_angle = w.motor.electricalAngle();
      if (dual) {
        const float center = 0.25f*(test.mid+test.positive+test.backFirst+test.backLast);
        const float correction = (center-angle)*int(w.motor.sensor_direction)*v8::polePairs;
        status.electricalZero = w.motor.zero_electric_angle =
            fmodf(status.electricalZero+correction+TWO_PI,TWO_PI);
      }
      status.direction = int(w.motor.sensor_direction);
    }
    status.aligned = ok;
  } else {
    const float directed = request.reverseJog ? -status.jogDeg : status.jogDeg;
    ok = ok && directed > 1 && directed < 45;
  }
  portENTER_CRITICAL(&stateLock);
  if (command.aligning == int(i) && command.generation == test.generation) {
    if (!ok) {
      disableOutputsLocked(request.jog ? "jog failed" : "alignment failed");
    } else if (request.probe) {
      command.aligning = -1;
      stopReason = i == 0 ? "right probe done" : "left probe done";
    } else if (request.jog) {
      if (!request.reverseJog) feedback.jogMask |= 1u << i;
      command.aligning = -1;
      stopReason = "jog done";
    } else {
      command.aligning = i == 0 ? 1 : -1;
      feedback.wheelsAligned = i == 1;
      stopReason = i == 0 ? "align left M1" : "aligned";
    }
  }
  portEXIT_CRITICAL(&stateLock);
}

// Extra transactions are diagnostic only. Never publish partial attitude data.
void compareBRead(Wheel& wheel, const Command& request) {
  uint8_t bytes[14];
  esp_err_t code;
  const uint32_t start = micros();
  const bool ok = readRegisters(wheel.bus, v8::imu2, 0x3B, bytes, request.extraBytes, &code);
  const uint32_t elapsed = micros() - start;
  portENTER_CRITICAL(&stateLock);
  if (feedback.extraBytes == request.extraBytes) {
    auto& stats = feedback.extraB;
    ++stats.reads;
    stats.maxUs = max(stats.maxUs, elapsed);
    if (!ok) {
      ++stats.failed;
      feedback.extraCode = code;
      if (command.generation == request.generation && command.aligning == 1)
        disableOutputsLocked("B comparison read failed");
    }
  }
  portEXIT_CRITICAL(&stateLock);
}

void publishImu(Wheel& wheel, unsigned index, uint8_t address) {
  ImuSample sample;
  const bool measuring = index < 2 &&
      (digitalRead(drivePins[0].enable) || digitalRead(drivePins[1].enable));
  const uint32_t started = micros();
  esp_err_t result;
  bool valid = readImu(wheel.bus, address, sample, &result);
  const uint32_t firstUs = micros() - started;
  const esp_err_t firstCode = result;
  // Retry fast failures only within this bus's encoder budget.
  // Reserve time for one more I2C request and the next encoder read. The
  // independent wheel watchdog remains active even if the driver blocks.
  bool retry = false;
  for (int attempt=0; attempt<2 && !valid; ++attempt) {
    if (result!=ESP_FAIL && result!=ESP_ERR_TIMEOUT) break;
    portENTER_CRITICAL(&stateLock);
    const uint32_t encoderAt = feedback.wheel[wheel.index].encoderAt;
    const uint32_t reserveUs = 1000u * wheel.bus.getTimeOut() + 500u;
    portEXIT_CRITICAL(&stateLock);
    if (!encoderAt || reserveUs>=imuRetryBudgetUs || micros()-encoderAt>=imuRetryBudgetUs-reserveUs) break;
    retry=true;
    delayMicroseconds(17);
    valid = readImu(wheel.bus, address, sample, &result);
  }
  const uint32_t elapsed = micros() - started;
  portENTER_CRITICAL(&stateLock);
  if (retry) {
    if (index == 0) {
      ++feedback.auxRetries;
      if (valid) ++feedback.auxRecovered;
    } else if (index==1) {
      ++feedback.loadRetries;
      if (valid) ++feedback.loadRecovered;
    }
  }
  if (!valid || retry) {
    feedback.imuCode[index] = valid ? firstCode : result;
    feedback.imuFailedUs[index] = valid ? firstUs : elapsed;
  }
  feedback.maxImuUs[index] = max(feedback.maxImuUs[index], elapsed);
  if (measuring) {
    auto& stats = feedback.probe[index];
    ++stats.reads;
    if (retry || !valid) ++stats.firstErrors;
    if (!valid) ++stats.failed;
    stats.maxUs = max(stats.maxUs, elapsed);
  }
  if (measuring && index == 0) {
    ++feedback.auxReads;
    if (!valid) ++feedback.auxFailures;
    feedback.auxMaxUs = max(feedback.auxMaxUs, elapsed);
    if (!valid && command.observeAux && command.aligning >= 0)
      disableOutputsLocked("IMU #1 probe read failed");
  }
  if (valid) {
    feedback.imu[index] = sample;
    if (index == 1) {
      feedback.primaryReadUs = elapsed;
      ++feedback.primarySamples;
      feedback.primaryMissing = false;
    }
  } else {
    ++feedback.imuErrors[index];
  }
  if (!valid && index == 1) {
    const bool consecutive = feedback.primaryMissing;
    feedback.primaryMissing = true;
    if (command.armed || command.legs || command.aligning >= 0) {
      const uint32_t now = micros();
      const auto& imu = feedback.imu;
      if (command.armed && command.mode==balance::Mode::Ride &&
          imu[1].timestamp && now-imu[1].timestamp<ride::recoveryUs) {
        ++feedback.held;
      } else if (!consecutive && (result == ESP_FAIL || result == ESP_ERR_TIMEOUT) &&
          now - feedback.wheel[1].encoderAt < focTimeoutUs &&
          (
#ifdef MOTOR_CAPTURE
           (command.jog && command.aligning>=0 && imu[1].timestamp && now-imu[1].timestamp<8000) ||
#endif
           (commandDeadline(command)>motionTimeoutUs && now-imu[1].timestamp<8000) ||
           corroborates(imu[1], imu[0], now) || corroborates(imu[1], imu[2], now))) {
        ++feedback.held;
      } else {
        disableOutputsLocked("IMU #2 read failed");
      }
    }
  }
  portEXIT_CRITICAL(&stateLock);
#ifdef S3_POLICY
  if(index==1) xTaskNotifyGive(policyTask);
#endif
}

void busTask(void* argument) {
  Wheel& wheel = *static_cast<Wheel*>(argument);
  const unsigned i = wheel.index;
  const bool isB = i == 1;
  bool firstImu = false;
  for (unsigned attempt = 0; attempt < 3 && !firstImu; ++attempt) {
    if (attempt) delay(10);
    firstImu = initializeImu(wheel.bus, isB ? v8::imu2 : v8::imu1);
  }
  uint8_t identity = 0;
  const bool gotId = !isB && readRegisters(wheel.bus, v8::imu3, 0x75, &identity, 1);
  bool otherImu = gotId && initializeImu(wheel.bus, v8::imu3);
  bool pcaReady = false;
  for (int attempt=0; isB && !pcaReady && attempt<3; ++attempt)
    pcaReady=initializePca(wheel.bus);
  WheelStatus status{};
#ifdef S3_CASCADE_ENCODER
  PolicyEncoder policyEncoder;
#endif
  for (int attempt=0; wheel.driver.initialized && !status.ready && attempt<3; ++attempt)
    status.ready=wheel.encoder.begin();
  if (status.ready) {
    wheel.motor.linkDriver(&wheel.driver);
    wheel.motor.linkSensor(&wheel.encoder);
    wheel.motor.foc_modulation = FOCModulationType::SpaceVectorPWM;
    wheel.motor.controller = MotionControlType::torque;
    wheel.motor.torque_controller = TorqueControlType::voltage;
    wheel.motor.voltage_limit = v8::maxWheelVolts;
    wheel.motor.voltage_sensor_align = v8::alignVolts;
#if !defined(S3_SHADOW) && !defined(PREVIEW_104)
    // SimpleFOC init enables the driver between two 500 ms delays.
    wheel.motor.init();
#endif
    wheel.motor.disable();
    if (validProfile(bootProfile)) {
      status.direction = bootProfile.direction[i];
      wheel.motor.sensor_direction = status.direction > 0 ? Direction::CW : Direction::CCW;
      status.electricalZero = wheel.motor.zero_electric_angle = bootProfile.zero[i];
      status.aligned = true;
    }
  }
  portENTER_CRITICAL(&stateLock);
  feedback.wheel[i] = status;
  if (validProfile(bootProfile) && feedback.wheel[0].aligned && feedback.wheel[1].aligned)
    feedback.wheelsAligned = true;
  if (isB) {
    feedback.pcaReady = pcaReady;
  }
  if (!firstImu) ++feedback.imuErrors[isB ? 1 : 0];
  if (!isB) feedback.imu3Id = gotId ? int(identity) : -1;
  if (!isB && !otherImu) ++feedback.imuErrors[2];
  portEXIT_CRITICAL(&stateLock);

  if (!isB) {
    const uint32_t hz = wheel.bus.getClock();
    portENTER_CRITICAL(&stateLock);
    feedback.busAHz = hz;
    portEXIT_CRITICAL(&stateLock);
  }
  const uint32_t start = micros();
  Periodic imuPeriod{start, isB ? v8::balancePeriodUs : v8::auxiliaryPeriodUs};
  uint32_t extraAt = 0;
  bool extraPending = false;
  Periodic secondImuPeriod{start + v8::auxiliaryPeriodUs / 2, v8::auxiliaryPeriodUs};
  Periodic legsPeriod{start + v8::balancePeriodUs / 2, v8::legPeriodUs};
  LegMotion motion;
  ride::WriteRecovery legRecovery;
  WheelTest test;
  int observedDrive = -1;
  uint32_t observedGeneration = 0;
  float baseline = 0;
  uint32_t legGeneration = 0;
  bool legsActive = false;
  uint32_t lastTick = 0, primaryMissed = 0, enabledGeneration = 0, lastAppliedSample = 0;
  bool enabled = false;
  uint32_t lastRepair = start;
  unsigned repairs = 0;
  for (;;) {
    const uint32_t ticks = ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(5));
    if (!ticks) {
      const Command pending = readCommand();
#ifdef RIDE_104
      if (pending.armed && pending.mode==balance::Mode::Ride) {
        if (ride::focExpired(micros(),lastTick ? lastTick : pending.updatedAt))
          stopOutputs("FOC scheduler timeout");
      } else
#endif
      if (enabled || pending.legs || pending.aligning >= 0) stopOutputs("FOC scheduler timeout");
      continue;
    }
    const Command request = readCommand();
    // The ordinary sweep deliberately suppresses A. Allow sampling to resume
    // before deciding whether that device actually needs reinitialization.
    if (!isB && request.aligning >= 0 && !request.observeAux) lastRepair = micros();
    // Restart just the failed sensor, never the power stage or USB controller.
    if (!request.armed && !request.legs && request.aligning < 0 && !enabled && !test.active &&
        !request.check3 && !request.pendingAHz && micros()-lastRepair >= 500000) {
      lastRepair = micros();
      const Feedback snapshot = readFeedback();
      if (snapshot.imu[i].timestamp && lastRepair-snapshot.imu[i].timestamp < 100000) {
        repairs = 0;
      } else if (repairs < 3) {
        ++repairs;
        firstImu = initializeImu(wheel.bus, isB ? v8::imu2 : v8::imu1);
        portENTER_CRITICAL(&stateLock);
        ++feedback.recoveries[i];
        portEXIT_CRITICAL(&stateLock);
      }
    }
    if (!isB && request.check3 && !enabled && !test.active && !request.armed &&
        !request.legs && request.aligning < 0) {
      ImuSample sample{};
      const bool found = readRegisters(wheel.bus, v8::imu3, 0x75, &identity, 1);
      otherImu = found && identity == 0x68 && initializeImu(wheel.bus, v8::imu3) &&
                 readImu(wheel.bus, v8::imu3, sample);
      portENTER_CRITICAL(&stateLock);
      feedback.imu3Id = found ? int(identity) : -1;
      feedback.imu[2] = sample;
      if (!otherImu) ++feedback.imuErrors[2];
      ++feedback.checks3;
      command.check3 = false;
      portEXIT_CRITICAL(&stateLock);
      continue;
    }
    // Only the owner of Wire changes its clock, between complete transactions.
    if (!isB && request.pendingAHz && !request.armed && !request.legs &&
        request.aligning < 0 && !enabled && !test.active) {
      const bool ok = wheel.bus.setClock(request.pendingAHz);
      const uint32_t hz = wheel.bus.getClock();
      portENTER_CRITICAL(&stateLock);
      feedback.busAHz = hz;
      command.pendingAHz = 0;
      if (!ok || hz != request.pendingAHz) disableOutputsLocked("bus A clock change failed");
      portEXIT_CRITICAL(&stateLock);
    }
    if (!request.legs) legsActive = false;
    const uint32_t now = micros();
    const bool fault = digitalRead(drivePins[i].fault) == LOW;
    if ((request.armed || request.aligning >= 0) && fault) stopOutputs("DengFOC NFLT");
    const bool commandFresh = now - request.updatedAt <= commandDeadline(request);
    const bool focFresh = !lastTick || !wheelStale(now,lastTick);
    if (((request.armed || request.legs || request.aligning >= 0) && !commandFresh) ||
        ((request.armed || request.aligning >= 0) && !focFresh)) {
      stopOutputs("FOC or command stale");
    }

    if (status.ready) {
      const bool wantEnabled = request.armed && status.aligned && !fault && commandFresh && focFresh;
      if (enabled && (!wantEnabled || enabledGeneration != request.generation)) {
        digitalWrite(drivePins[i].enable, LOW);
        wheel.motor.disable();
        enabled = false;
      }
      if (wantEnabled && !enabled) {
        wheel.motor.voltage.q = 0;
        wheel.motor.voltage.d = 0;
        wheel.motor.enable();
        enabled = enableWheel(i, -1, request.generation);
        enabledGeneration = request.generation;
        status.lastQ=status.peakQ=0;
        status.maxApply = status.maxPwmWait = status.maxReadToApply = status.appliedSamples = 0;
        if (!enabled) wheel.motor.disable();
      }
      if (enabled) {
        wheel.motor.voltage_limit = balance::driveLimit(request.mode);
        wheel.motor.move(request.volts[i]);
        wheel.motor.voltage_limit = v8::maxWheelVolts;
        wheel.motor.loopFOC();
        status.lastQ=wheel.motor.voltage.q;
        status.peakQ=fmaxf(status.peakQ,fabsf(status.lastQ));
        if (!wheel.encoder.healthy && (request.mode!=balance::Mode::Ride ||
            !status.encoderAt || micros()-status.encoderAt>=focTimeoutUs)) {
          stopOutputs("wheel encoder read failed");
        } else if (wheel.encoder.healthy && request.sampleAt && request.sampleAt != lastAppliedSample) {
          const uint32_t appliedAt = micros();
#if defined(S50_TRACE) || defined(TRACE_104)
          status.tracedSample=request.sampleAt;
          status.tracedAt=appliedAt;
#endif
          status.maxApply = max(status.maxApply, appliedAt - request.sampleAt);
          status.maxPwmWait = max(status.maxPwmWait, appliedAt - request.voltageAt);
          status.maxReadToApply = max(status.maxReadToApply, appliedAt - request.sampleAt + request.imuReadUs);
          ++status.appliedSamples;
          lastAppliedSample = request.sampleAt;
        }
      } else {
        if (!(test.active && request.jog && request.aligning == int(i))) wheel.encoder.update();
        if (request.aligning >= 0 && wheel.encoder.healthy) {
          if (observedGeneration != request.generation || observedDrive != request.aligning) {
            observedGeneration = request.generation;
            observedDrive = request.aligning;
            baseline = wheel.encoder.getAngle();
            status.peakDeg = 0;
          }
          const float travel = fabsf(wheel.encoder.getAngle() - baseline) * RAD_TO_DEG;
          status.peakDeg = max(status.peakDeg, travel);
#ifndef FORCE_CAPTURE
          if (observedDrive != dualLoad && observedDrive != int(i) && travel > 8.f) {
            stopOutputs("unexpected opposite wheel motion");
          }
#endif
        }
        testWheel(wheel, status, test, request, now, commandFresh && focFresh);
      }
      if (wheel.encoder.healthy) {
        status.rawDeg = wheel.encoder.getMechanicalAngle() * RAD_TO_DEG;
        status.encoderAt = micros();
#ifdef S3_CASCADE_ENCODER
        status.policySpeed=policyEncoder.update(status.rawDeg,status.encoderAt);
#endif
      }
      if (enabled) status.speed = wheel.motor.shaft_velocity;
      else status.speed = status.aligned ? wheel.motor.shaftVelocity() :
                          wheel.motor.LPF_velocity(wheel.encoder.getVelocity());
      status.errors = wheel.encoder.readFailures;
      status.reads = wheel.encoder.reads;
      status.longestUs = wheel.encoder.longestUs;
      status.encoderError = wheel.encoder.lastError;
      status.initialMagnet = wheel.encoder.magnetStatus;
      if (lastTick) status.maxGap = max(status.maxGap, now - lastTick);
      lastTick = now;
      if (status.cycles > 1) status.missed += ticks - 1;
      ++status.cycles;
    }
    portENTER_CRITICAL(&stateLock);
    feedback.wheel[i] = status;
    portEXIT_CRITICAL(&stateLock);

    // During wheel tests reserve A for its encoder; resume auxiliary IMUs at rest.
    // The primary IMU on bus B and both encoder watchdogs stay active.
    const bool isolateA = !isB && request.aligning >= 0;
#ifdef S3_POLICY
    if (isB && imuPeriod.period != s3actor::periodUs && shadowCalibrated.load()) {
      imuPeriod.next += s3actor::periodUs - imuPeriod.period;
      imuPeriod.period = s3actor::periodUs;
    }
#endif
    if ((!isolateA || request.observeAux) && firstImu && imuPeriod.due(now, isB ? &primaryMissed : nullptr)) {
      if (isB && request.aligning == 1 && request.shiftUs) delayMicroseconds(request.shiftUs);
      publishImu(wheel, isB ? 1 : 0, isB ? v8::imu2 : v8::imu1);
      if (isB) {
        extraPending = request.aligning == 1 && request.extraBytes;
        extraAt = imuPeriod.next - v8::balancePeriodUs / 2;
        portENTER_CRITICAL(&stateLock);
        feedback.primaryMissed = primaryMissed;
        portEXIT_CRITICAL(&stateLock);
      }
    } else if (isB && extraPending && request.aligning == 1 && request.extraBytes &&
               int32_t(now - extraAt) >= 0 && digitalRead(drivePins[1].enable)) {
      extraPending = false;
      if (int32_t(imuPeriod.next - now) >= 1000) compareBRead(wheel, request);
    } else if (!isolateA && otherImu && secondImuPeriod.due(now)) {
      publishImu(wheel, 2, v8::imu3);
    } else if (pcaReady && request.legs && !(request.benchHome && request.homeAt) && legsPeriod.due(now)) {
      if (!legsActive || legGeneration != request.generation) {
        motion = LegMotion{};
        legRecovery = {};
        legGeneration = request.generation;
        legsActive = true;
        legsPeriod.next = now + v8::legPeriodUs;
      }
      uint16_t pulses[4];
      LegMotion nextMotion=motion;
      if (legRecovery.expired(now)) {
        stopOutputs("PCA9685 write timeout");
#ifdef RIDE_104
      } else if (!pairPulses(request.left104,request.right104,pulses,request.trim)) {
#else
      } else if (!nextMotion.advance(request.height, request.roll, pulses, request.trim)) {
#endif
        stopOutputs("leg target outside calibrated range");
      } else if (!writeLegPulses(wheel.bus, pulses)) {
        if (request.mode==balance::Mode::Ride) {
          portENTER_CRITICAL(&stateLock);
          ++feedback.legFailures;
          portEXIT_CRITICAL(&stateLock);
          legRecovery.failed(now);
          legsPeriod.next=now+5000;
        } else stopOutputs("PCA9685 write failed");
      } else {
        if (legRecovery.pending) legsPeriod.next=micros()+v8::legPeriodUs;
        legRecovery={};
#ifdef RIDE_104
        // The D8 adapter already applies the 1 mm per frame leg rate limit.
        motion.left.position=request.left104;
        motion.right.position=request.right104;
#else
        motion=nextMotion;
#endif
        portENTER_CRITICAL(&stateLock);
        if (command.legs && command.generation == request.generation) {
          feedback.legLeftMm=motion.left.position;
          feedback.legRightMm=motion.right.position;
          ++feedback.legWrites;
          digitalWrite(v8::pcaOe, LOW);
          if (command.benchHome) command.homeAt = micros();
        }
        portEXIT_CRITICAL(&stateLock);
      }
    }
  }
}

void notifyBusTasks(void*) {
  // ESP timer task runs independently of both potentially blocking Wire calls.
  portENTER_CRITICAL(&stateLock);
  const bool driving = command.armed || command.aligning >= 0;
  if (driving || command.legs) {
    const uint32_t now = micros();
    if (command.aligning == dualLoad && now - command.loadStarted >= loadDurationUs)
      disableOutputsLocked("load complete");
    else if (command.aligning == dualLoad && now - command.loadStarted > 20000 &&
             (!digitalRead(drivePins[0].enable) || !digitalRead(drivePins[1].enable)))
      disableOutputsLocked("load enable mismatch");
    else if (driving && (wheelStale(now,feedback.wheel[0].encoderAt) ||
                         wheelStale(now,feedback.wheel[1].encoderAt))) {
      const uint32_t pins = GPIO.in;
      const bool a = wheelStale(now,feedback.wheel[0].encoderAt);
      feedback.staleBus = a ? 1 : 2;
      feedback.lineLevels = ((pins >> v8::i2cA_Sda & 1) << 3) |
                            ((pins >> v8::i2cA_Scl & 1) << 2) |
                            ((pins >> v8::i2cB_Sda & 1) << 1) | (pins >> v8::i2cB_Scl & 1);
      disableOutputsLocked(a ? "watchdog: bus A stale" : "watchdog: bus B stale");
    }
    else if (now - feedback.imu[1].timestamp > commandDeadline(command))
      disableOutputsLocked("watchdog: IMU stale");
    else if (now - command.updatedAt > commandDeadline(command))
      disableOutputsLocked("watchdog: command stale");
  }
  portEXIT_CRITICAL(&stateLock);
  for (auto worker : workers) xTaskNotifyGive(worker);
}

std::array<int16_t, bfs::SbusRx::NUM_CH()> channels{};
uint32_t lastRc = 0, sampleTime = 0, maxResponse = 0, samplesConsumed = 0, controlMissed = 0;
float pitch = 0, pitchRate = 0, gyroBias = 0, biasSum = 0;
bool zeroed = false, zeroing = true, rcValid = false;
unsigned zeroCount = 0;
uint32_t rcFrames = 0, rcErrors = 0;
uint8_t validFrames = 0;
constexpr int standStickDeadband = 90;
constexpr uint32_t standStickDwellUs = 150000;
uint32_t standStickOutsideAt = 0;
bool standStickOutside = false;

bool standSticksNeutral() {
  return abs(channels[0]-1000)<=standStickDeadband &&
         abs(channels[1]-1000)<=standStickDeadband &&
         abs(channels[3]-1000)<=standStickDeadband;
}

float stick(unsigned channel) {
  const int delta = channels[channel] - 1000;
  if (abs(delta) <= 35) return 0;
  const float extent = 800.f;
  return copysignf(fminf(1.f, (abs(delta)-35.f)/(extent-35.f)), float(delta));
}

bool encodersFresh(const Feedback& state, uint32_t now, bool riding=false) {
  for (const auto& wheel : state.wheel) {
    if (!wheel.ready || !wheel.encoderAt || (riding ? wheelStale(now,wheel.encoderAt) : now-wheel.encoderAt>motionTimeoutUs)) return false;
  }
  return true;
}

void receiveControls() {
  const uint32_t now = micros();
  if (now - lastRc > rcTimeoutUs) {
    validFrames = 0;
    rcValid = false;
  }
  if (receiver.Read()) {
    ++rcFrames;
    const auto next = receiver.ch();
    // MC7RE v2 continues sending unflagged frames with CH3=40 on RF loss.
    bool good = !receiver.failsafe();
#ifdef RIDE_104
    // 055 bench logs include CH4=1904. CH3=40 on RF loss must still trip.
    for (unsigned i = 0; i < 4; ++i) good &= p104::channelValid(next[i]);
#else
    for (unsigned i = 0; i < 4; ++i) good &= next[i] >= 120 && next[i] <= 1900;
#endif
    if (runChannel) good &= next[runChannel-1] >= 120 && next[runChannel-1] <= 1900;
    const bool lost = receiver.lost_frame();
    // Never refresh the link timer on a dropped frame or hide a stop request.
    if (good && lost && rcValid && now-lastRc < rcTimeoutUs &&
        (!runChannel || next[runChannel-1] > 1600)) {
      ++rcErrors;
      return;
    }
    good &= !lost;
    channels = next;
    if (!good) {
#ifdef RIDE_104
      portENTER_CRITICAL(&stateLock);
      for(int j=0;j<5;j++)rideLive.ch[j]=next[j];
      portEXIT_CRITICAL(&stateLock);
#endif
      ++rcErrors;
      validFrames = 0;
    } else {
      if (validFrames < 5) ++validFrames;
      lastRc = now;
    }
    rcValid = validFrames == 5;
  }
  if (!rcValid) {
    const Command active = readCommand();
    if (active.armed || active.legs || active.aligning >= 0) stopOutputs("RC invalid");
  }
}

void updateAttitude(const ImuSample& sample) {
  const auto axes = balance::pitchSample(sample.ax,sample.ay,sample.az,sample.gy,sample.gz);
  const float accelPitch = axes.angle;
  const float rawRate = axes.rate;
  const float dt = (sample.timestamp - sampleTime) * 1.0e-6f;
  sampleTime = sample.timestamp;
  if (zeroing) {
    const float norm2 = sample.ax * sample.ax + sample.ay * sample.ay + sample.az * sample.az;
    if (norm2 >= 0.81f && norm2 <= 1.21f && fabsf(sample.gx) < 5 &&
        fabsf(sample.gy) < 5 && fabsf(sample.gz) < 5) {
      biasSum += rawRate;
      if (++zeroCount == zeroSamples) {
        gyroBias = biasSum / zeroCount;
        zeroed = true;
        zeroing = false;
      }
    } else {
      zeroCount = 0;
      biasSum = 0;
    }
  }
  pitchRate = rawRate - gyroBias;
  // Downweight apparent pitch during translation and mechanical shocks.
  const float g2 = sample.ax*sample.ax + sample.ay*sample.ay + sample.az*sample.az;
  const float tau = (fabsf(g2-1.f)>.12f || fabsf(accelPitch-pitch)>5.f) ? 1.2f : .35f;
  const float alpha = tau / (tau + dt);
  pitch = dt < motionTimeoutUs * 1.0e-6f ? alpha * (pitch + pitchRate * dt) +
                                           (1 - alpha) * accelPitch : accelPitch;
}

// Trim is copied to the bus task only when enabling legs.
float legTrimDeg[4];

void handleTrim(const char* line, bool idle) {
  const char* names[] = {"LF", "LR", "RF", "RR"};
  if (strcmp(line, "trim")) {
    if (!idle) {
      Serial.println("Stop outputs before changing trim.");
      return;
    }
    if (!strcmp(line, "trim reset")) {
      memcpy(legTrimDeg, v8::defaultLegTrimDeg, sizeof(legTrimDeg));
    } else {
      unsigned i = 0;
      while (i < 4 && strncmp(line + 5, names[i], 2)) ++i;
      char* end = nullptr;
      if (i == 4 || line[7] != ' ') {
        Serial.println("Use trim LF|LR|RF|RR degrees, or trim reset");
        return;
      }
      const float value = strtof(line + 8, &end);
      if (end == line + 8 || *end || !isfinite(value) || fabsf(value) > v8::maxLegTrimDeg) {
        Serial.println("Invalid trim or outside trim limit.");
        return;
      }
      legTrimDeg[i] = value;
    }
  }
  Serial.printf("trim deg LF=%.2f LR=%.2f RF=%.2f RR=%.2f\n",
                legTrimDeg[0], legTrimDeg[1], legTrimDeg[2], legTrimDeg[3]);
}

float desiredLegHeight() {
  const float input = stick(2);
  const float travel = input < 0 ? v8::legHomeMm - v8::legMinMm : v8::legMaxMm - v8::legHomeMm;
  return v8::legHomeMm + input * travel;
}

void remoteStart(const Feedback& state) {
  static uint32_t frame = 0, lastGeneration = 0;
  const Command c = readCommand();
  if (trial && (c.generation != trialGeneration || !rcValid ||
                (!c.starting && !c.armed && micros()-trialAt>60000000u))) {
    if (c.armed || c.starting) stopOutputs("trial cancelled");
    trial = false;
    runChannel = 0;
    gate = {};
    return;
  }
  if (lastGeneration != c.generation || !rcValid) gate = {};
  lastGeneration = c.generation;
  if (!runChannel || !rcValid || frame == rcFrames) return;
  frame = rcFrames;
  const uint32_t now = micros();
  const int sw = channels[runChannel-1];
  const bool neutral = trial && trialStand ? standSticksNeutral() :
                       !stick(0) && !stick(1) && !stick(3);
  const bool healthy = serviceReady && state.wheelsAligned && state.pcaReady &&
    state.wheel[0].aligned && state.wheel[1].aligned && zeroed && !state.primaryMissing &&
    sampleTime && now-sampleTime < motionTimeoutUs && encodersFresh(state, now) &&
    (trial ? (trialRecovery ? balance::recoveryStart(pitch-level) : balance::trialUpright(pitch-level)) :
             fabsf(pitch-level)<armAngle) &&
    fabsf(pitchRate) < 8 && neutral &&
    fabsf(state.wheel[0].speed) < 0.5f && fabsf(state.wheel[1].speed) < 0.5f &&
    digitalRead(drivePins[0].fault) && digitalRead(drivePins[1].fault);
  if (c.armed || c.starting) {
    if (sw <= 1600) { stopOutputs("RC stop"); return; }
    if (c.armed) return;
    if (!healthy || now-c.loadStarted > 2000000) { stopOutputs("start interrupted"); return; }
    if (now-c.loadStarted < 800000 || digitalRead(v8::pcaOe)) return;
    controller = {};
    standStickOutside = false;
    for (auto& limiter : lowSpeed) limiter = {};
    armedAt = now;
    lastPitchPScale = trial && trialStand ? standPitchPScale : 1.f;
    balanceStartedUs = esp_timer_get_time();
    balanceElapsedUs = 0;
    balancePeakPitch = 0;
    lastStepAt = now;
    maxStepGapUs = 0;
    latencyPeak = {};
    skippedAtArm = controlMissed;
    balanceSkips = 0;
    recorded = dumpIndex = dumpEnd = 0;
    heightLive = false;
    portENTER_CRITICAL(&stateLock);
    if (command.generation == c.generation && command.starting) {
      command.starting = false;
      command.armed = true;
      command.mode = !trial || trialStand ? balance::Mode::Ride :
                     trialBoost ? balance::Mode::Boost :
                     trialRecovery ? balance::Mode::Recovery : balance::Mode::Trial;
      command.updatedAt = now;
      command.sampleAt = 0;
      command.volts[0] = command.volts[1] = 0;
      stopReason = "balance";
    }
    portEXIT_CRITICAL(&stateLock);
    return;
  }
  if (!gate.frame(sw, healthy && !c.legs && c.aligning < 0 && !c.check3 && !c.pendingAHz &&
                  !digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable))) return;
  portENTER_CRITICAL(&stateLock);
  if (command.generation == c.generation) {
    ++command.generation;
    command.legs = command.starting = true;
    if (trial) trialGeneration = command.generation;
    command.updatedAt = command.loadStarted = now;
    command.height = v8::legHomeMm;
    command.roll = 0;
    memcpy(command.trim, legTrimDeg, sizeof(legTrimDeg));
    stopReason = "centering legs";
  }
  portEXIT_CRITICAL(&stateLock);
}

void updateMotion(const Feedback& state,uint32_t attitudeStarted,uint32_t attitudeDone) {
  static uint32_t lastSample = 0;
  const float dt = (sampleTime-lastSample)*1.e-6f;
  lastSample = sampleTime;
  const uint32_t now = micros();
  const Command previous = readCommand();
  if (previous.benchHome) {
    if (channels[4]<120 || channels[4]>=400 || !rcValid || stick(0)!=0 || stick(1)!=0 ||
        fabsf(pitch-level)>fallAngle ||
        (previous.homeAt && (digitalRead(v8::pcaOe) || now-previous.homeAt>120000000u))) {
      stopOutputs("bench hold cancelled");
      return;
    }
    if (previous.aligning < 0) {
      portENTER_CRITICAL(&stateLock);
      if (command.generation == previous.generation) command.updatedAt = now;
      portEXIT_CRITICAL(&stateLock);
      return;
    }
  }
  if (previous.aligning >= 0) {
    if (!rcValid || channels[4]<120 || channels[4]>=400 ||
        stick(0) != 0 || stick(1) != 0 || !encodersFresh(state, now)) {
      stopOutputs("wheel test input lost or moved");
    } else {
      portENTER_CRITICAL(&stateLock);
      if (command.generation == previous.generation) command.updatedAt = now;
      portEXIT_CRITICAL(&stateLock);
    }
    return;
  }
  if (!previous.armed && !previous.legs) return;
  if (previous.armed && trial) {
    const bool recovery = trialRecovery;
    const bool expired = !trialStand && now-armedAt >= (recovery ? 900000u : 3000000u);
    const float error = pitch-level;
    const bool angleLimit = recovery ? !balance::recoveryTravel(error) :
                            fabsf(error) > (trialStand ? fallAngle : 15.f);
    balanceElapsedUs = esp_timer_get_time()-balanceStartedUs;
    balancePeakPitch = fmaxf(balancePeakPitch,fabsf(error));
    if (trialStand) {
      const bool outside = !standSticksNeutral();
      if (outside && !standStickOutside) standStickOutsideAt = now;
      standStickOutside = outside;
    }
    const bool stickMoved = trialStand ?
      standStickOutside && now-standStickOutsideAt>=standStickDwellUs :
      stick(0)!=0 || stick(1)!=0 || stick(3)!=0;
    const char* reason = expired ? "trial complete" : angleLimit ? "trial pitch limit" :
      fabsf(state.wheel[0].speed)>15 || fabsf(state.wheel[1].speed)>15 ? "trial wheel speed limit" :
      stickMoved ? "trial stick moved" : nullptr;
    if (reason) {
      stopOutputs(reason);
      return;
    }
  }
  if (!rcValid || !sampleTime || now - sampleTime > motionTimeoutUs ||
      (previous.armed && (!encodersFresh(state, now) ||
                          fabsf(state.wheel[0].speed)>=balance::wheelLimit(0) ||
                          fabsf(state.wheel[1].speed)>=balance::wheelLimit(1))) || fabsf(pitch-level) > fallAngle) {
    stopOutputs("SBUS, feedback or tilt limit");
    return;
  }
  const int right = v8::rawForwardSign[0] * state.wheel[0].direction;
  const int left = v8::rawForwardSign[1] * state.wheel[1].direction;
  const float rightSpeed = right * state.wheel[0].speed;
  const float leftSpeed = left * state.wheel[1].speed;
  const float speed = (rightSpeed + leftSpeed) * 0.5f;
  // Nose-down is negative pitch. To catch a forward fall both wheels drive forward.
  if (previous.armed) {
    maxStepGapUs = max(maxStepGapUs, now-lastStepAt);
    lastStepAt = now;
    balanceSkips = controlMissed-skippedAtArm;
    if (!trial && stick(2) == 0) heightLive = true;
    controller.step(dt, trial ? 0.f : -stick(1), trial ? 0.f : stick(0), speed, pitch-level, pitchRate,
                    heightLive ? stick(2) : 0.f, trial ? 0.f : balance::rollStick(stick(3)), speedLimit,previous.mode,
                    trial ? trialLeadSeconds : 0.f,lastPitchPScale,
                    trial && trialStand,fabsf(rightSpeed-leftSpeed)<2.f);
    history[recorded++ % traceSize] = {now-armedAt,pitch-level,pitchRate,
        rightSpeed,leftSpeed,controller.tilt,controller.drive,controller.trim};
  }
  const float drive = controller.drive, turn = controller.turn;
  const float limit = balance::driveLimit(previous.mode);
  float volts[] = {
      right * constrain(drive - turn, -limit, limit),
      left * constrain(drive + turn, -limit, limit),
  };
  if (previous.armed && previous.mode == balance::Mode::Ride)
    for (int i=0;i<2;i++) volts[i]=lowSpeed[i].apply(dt,volts[i],state.wheel[i].speed);
  const float height = previous.starting ? v8::legHomeMm :
                       previous.armed ? controller.height : desiredLegHeight();
  const float roll = previous.starting ? 0.f :
                     previous.armed ? controller.roll : v8::legRollMaxDeg * balance::rollStick(stick(3));
  portENTER_CRITICAL(&stateLock);
  if (command.generation == previous.generation) {
    if (command.armed) {
      const uint32_t published = micros();
      command.volts[0] = volts[0];
      command.volts[1] = volts[1];
      command.sampleAt = sampleTime;
      command.imuReadUs = state.primaryReadUs;
      command.voltageAt = published;
      latencyPeak.imuRead = max(latencyPeak.imuRead,state.primaryReadUs);
      latencyPeak.dispatch = max(latencyPeak.dispatch,attitudeStarted-sampleTime);
      latencyPeak.attitude = max(latencyPeak.attitude,attitudeDone-attitudeStarted);
      latencyPeak.control = max(latencyPeak.control,published-attitudeDone);
    }
    if (command.legs && previous.legs) {
      command.height = height;
      command.roll = roll;
    }
    if (command.armed || command.legs) command.updatedAt = now;
  }
  portEXIT_CRITICAL(&stateLock);
  maxResponse = max(maxResponse, now - sampleTime);
}

void handleCommand(const char* line, const Feedback& state) {
  const Command current = readCommand();
  const uint32_t now = micros();
  const bool load = !strcmp(line, "load2");
  const bool recovery = !strcmp(line,"recover45") || !strcmp(line,"recover65");
  const bool stand = !strcmp(line,"stand65");
  const bool lead = !strcmp(line,"leadR") || !strcmp(line,"leadL");
  const unsigned stages = !strcmp(line,"fitpair") ? 1 : lead ? 5 : !strcmp(line,"spinR4") || !strcmp(line,"spinL4") ? 2 :
                          !strcmp(line,"spinR6") || !strcmp(line,"spinL6") ? 4 :
                          !strcmp(line,"spinRmax") || !strcmp(line,"spinLmax") ? 5 : 0;
  const uint8_t extraBytes = !strcmp(line, "probeLeft1.5d2") ? 2 : !strcmp(line, "probeLeft1.5d14") ? 14 : 0;
  const uint8_t shiftUs = !strcmp(line, "probeLeft1.5f") ? 13 : 0;
  const bool sweepAux = extraBytes || shiftUs || !strcmp(line, "probeRight1.5a") || !strcmp(line, "probeLeft1.5a") ||
                        !strcmp(line, "probeRight4.0a") || !strcmp(line, "probeLeft4.0a");
  const bool observeAux = sweepAux || !strcmp(line, "jog1+3a") || !strcmp(line, "jog1-3a");
  const bool strongJog = (observeAux && !sweepAux) || !strcmp(line, "jog1+3") || !strcmp(line, "jog2+3") ||
                         !strcmp(line, "jog1-3") || !strcmp(line, "jog2-3");
  const bool reverseJog = !strcmp(line, "jog1-") || !strcmp(line, "jog2-") ||
                          (strongJog && line[4] == '-');
  const bool rampJog = strongJog || reverseJog || !strcmp(line, "jog1+") || !strcmp(line, "jog2+");
  const bool leftProbe = !strncmp(line, "probeLeft", 9);
  const bool rightProbe = !strncmp(line, "probeRight", 10);
  const bool align = !strncmp(line, "align", 5);
  const bool probe = leftProbe || rightProbe;
  const char* suffix = line + (leftProbe ? 9 : rightProbe ? 10 : align ? 5 : 0);
  float testVolts = 0;
  if (probe || align) {
    if (!*suffix) testVolts = probe ? 1.f : v8::alignVolts;
    else if (!strcmp(suffix, "0.8")) testVolts = 0.8f;
    else if (!strcmp(suffix, "1.0")) testVolts = 1.f;
    else if (extraBytes || shiftUs || (sweepAux && !strcmp(suffix, "1.5a")) || !strcmp(suffix, "1.5")) testVolts = 1.5f;
    else if (!strcmp(suffix, "2.0")) testVolts = 2.f;
    else if (!strcmp(suffix, "3.0")) testVolts = 3.f;
    else if (sweepAux || !strcmp(suffix, "4.0")) testVolts = 4.f;
  }
  const bool neutral = rcValid && stick(0) == 0 && stick(1) == 0;
  const bool upright = sampleTime && now - sampleTime <= motionTimeoutUs && fabsf(pitch) < armAngle;
  if (!strcmp(line, "stop")) {
    stopOutputs("manual stop");
  } else if (trial) {
    return;
  } else if (!strcmp(line,"standstat") && !current.armed && !current.legs && current.aligning<0) {
    Serial.printf("stand_ms=%llu reached_10s=%d peak_pitch=%.2f frames=%lu pitch_p_scale=%.2f level_deg=%.2f balance_bias_deg=%.2f balance_target_deg=%.2f\n",
                  (unsigned long long)(balanceElapsedUs/1000),balanceElapsedUs>=10000000,
                  balancePeakPitch,(unsigned long)recorded,lastPitchPScale,
                  level,controller.trim,level+controller.trim);
  } else if ((!strcmp(line,"pitchlead0") || !strcmp(line,"pitchlead6")) &&
             !current.armed && !current.legs && current.aligning<0) {
    trialLeadSeconds = !strcmp(line,"pitchlead6") ? .006f : 0.f;
  } else if ((!strcmp(line,"pitchp100") || !strcmp(line,"pitchp125")) &&
             !current.armed && !current.legs && current.aligning<0) {
    standPitchPScale = !strcmp(line,"pitchp125") ? 1.25f : 1.f;
    Serial.printf("stand_pitch_p_scale=%.2f\n",standPitchPScale);
  } else if (!strcmp(line,"latency") && !current.armed && !current.legs && current.aligning<0) {
    Serial.printf("latency_us imu_read=%lu dispatch=%lu attitude=%lu control=%lu pwm_wait_RL=%lu,%lu read_done_to_pwm_RL=%lu,%lu read_start_to_pwm_RL=%lu,%lu applied_RL=%lu,%lu lead_ms=%.0f\n",
                  (unsigned long)latencyPeak.imuRead,(unsigned long)latencyPeak.dispatch,
                  (unsigned long)latencyPeak.attitude,(unsigned long)latencyPeak.control,
                  (unsigned long)state.wheel[0].maxPwmWait,(unsigned long)state.wheel[1].maxPwmWait,
                  (unsigned long)state.wheel[0].maxApply,(unsigned long)state.wheel[1].maxApply,
                  (unsigned long)state.wheel[0].maxReadToApply,(unsigned long)state.wheel[1].maxReadToApply,
                  (unsigned long)state.wheel[0].appliedSamples,(unsigned long)state.wheel[1].appliedSamples,
                  trialLeadSeconds*1000.f);
  } else if (!strcmp(line,"trace") && !current.legs && !current.armed && current.aligning<0) {
    dumpEnd = recorded;
    dumpIndex = recorded > traceSize ? recorded-traceSize : 0;
    Serial.printf("trace count=%lu\n",(unsigned long)(dumpEnd-dumpIndex));
  } else if ((!strcmp(line,"trial5") || !strcmp(line,"trial45") || recovery || stand) &&
             !runChannel && leveled && zeroed &&
             (stand ? rcValid && standSticksNeutral() : neutral && !stick(3)) &&
             !current.armed && !current.legs && current.aligning<0 &&
             channels[4]>=120 && channels[4]<400 && state.wheelsAligned && state.jogMask==3 &&
             (recovery ? balance::recoveryStart(pitch-level) : balance::trialUpright(pitch-level)) &&
             fabsf(pitchRate)<5 && encodersFresh(state,now)) {
    trial = true;
    trialBoost = !strcmp(line,"trial45") || !strcmp(line,"recover45");
    trialRecovery = recovery;
    trialStand = stand;
    trialAt = now;
    trialGeneration = current.generation;
    gate = {};
    runChannel = 5;
  } else if (current.pendingAHz || current.check3) {
    Serial.println("Waiting for bus A.");
  } else if (!strcmp(line, "check3") && serviceReady && !current.armed && !current.legs &&
             current.aligning < 0 && !digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable)) {
    portENTER_CRITICAL(&stateLock);
    command.check3 = true;
    portEXIT_CRITICAL(&stateLock);
  } else if ((!strcmp(line, "a300") || !strcmp(line, "a350") || !strcmp(line, "a400")) &&
             serviceReady && !current.armed && !current.legs && current.aligning < 0 &&
             !digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable)) {
    portENTER_CRITICAL(&stateLock);
    command.pendingAHz = !strcmp(line, "a300") ? 300000 : !strcmp(line, "a350") ? 350000 : 400000;
    portEXIT_CRITICAL(&stateLock);
  } else if (!strcmp(line, "trim") || !strncmp(line, "trim ", 5)) {
    handleTrim(line, !current.armed && !current.legs && current.aligning < 0);
  } else if (!strcmp(line, "zero") && !current.armed && !current.legs && current.aligning < 0) {
    zeroed = false;
    zeroing = true;
    zeroCount = 0;
    biasSum = 0;
  } else if ((!strcmp(line,"pace5") || !strcmp(line,"pace10") || !strcmp(line,"pace15")) &&
             neutral && channels[4]>=120 && channels[4]<400 && !current.armed &&
             !current.legs && current.aligning<0) {
    speedLimit = !strcmp(line,"pace5") ? 5.f : !strcmp(line,"pace10") ? 10.f : 15.f;
    gate = {};
  } else if (!strcmp(line,"benchhome") && serviceReady && state.pcaReady && neutral &&
             channels[4]>=120 && channels[4]<400 && zeroed && !current.armed && !current.legs &&
             current.aligning<0 && sampleTime && now-sampleTime<motionTimeoutUs &&
             fabsf(pitch-level)<fallAngle && fabsf(pitchRate)<3 &&
             !digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable)) {
    portENTER_CRITICAL(&stateLock);
    ++command.generation;
    command.legs = command.benchHome = true;
    command.updatedAt = now;
    command.homeAt = 0;
    command.height = v8::legHomeMm;
    command.roll = 0;
    memcpy(command.trim,legTrimDeg,sizeof(legTrimDeg));
    stopReason = "bench home";
    portEXIT_CRITICAL(&stateLock);
  } else if (((testVolts > 0 && testVolts <= v8::maxAlignVolts) ||
              load || stages || rampJog || !strcmp(line, "jog1") || !strcmp(line, "jog2")) &&
             serviceReady && neutral && channels[4]>=120 && channels[4]<400 &&
             !current.armed && current.legs && current.benchHome && current.homeAt &&
             now-current.homeAt>=1000000 && now-current.homeAt<95000000 &&
             !digitalRead(v8::pcaOe) && current.aligning < 0 &&
             encodersFresh(state, now) && sampleTime && now - sampleTime < motionTimeoutUs &&
             fabsf(state.wheel[0].speed) < 0.5f && fabsf(state.wheel[1].speed) < 0.5f &&
             digitalRead(drivePins[0].fault) && digitalRead(drivePins[1].fault) &&
             (!(load || stages || extraBytes || shiftUs) || (zeroed && fabsf(pitchRate) < 3.f &&
                        !digitalRead(drivePins[0].enable) && !digitalRead(drivePins[1].enable))) &&
             (!observeAux || (state.imu[0].timestamp && now - state.imu[0].timestamp < 30000)) &&
             (line[0] != 'j' || state.wheelsAligned)) {
    portENTER_CRITICAL(&stateLock);
    if (command.generation == current.generation) {
      ++command.generation;
      command.updatedAt = now;
      command.jog = line[0] == 'j';
      command.stages = stages;
      command.lead = lead;
      command.observeAux = observeAux;
      command.extraBytes = feedback.extraBytes = extraBytes;
      command.shiftUs = feedback.shiftUs = shiftUs;
      feedback.staleBus = feedback.lineLevels = 0;
      feedback.extraB = {};
      feedback.extraCode = 0;
      feedback.auxReads = feedback.auxFailures = feedback.auxMaxUs = 0;
      for (auto& stats : feedback.probe) stats = {};
      command.reverseJog = reverseJog;
      command.rampJog = rampJog;
      command.jogLimit = strongJog ? 3.f : 2.f;
      command.probe = probe;
      command.alignmentVolts = testVolts;
      if (!command.jog) {
        feedback.wheelsAligned = false;
        feedback.jogMask = 0;
        runChannel = 0;
      }
      command.loadStarted = now;
      command.aligning = load ? dualLoad : stages ? int(line[4]=='L') : command.jog ? line[3] - '1' : leftProbe ? 1 : 0;
      stopReason = load ? "static load 2V" : command.jog ? "wheel jog" : leftProbe ? "probe left M1" : rightProbe ? "probe right M2" : "align right M2";
      if (stages) stopReason = command.aligning ? "spin left" : "spin right";
    }
    portEXIT_CRITICAL(&stateLock);
  } else if (!strcmp(line, "level") && !current.armed && !current.legs &&
             current.aligning < 0 && zeroed && fabsf(pitch)<10 && fabsf(pitchRate)<1 &&
             sampleTime && now-sampleTime<8000) {
    level = pitch;
    leveled = true;
    gate = {};
  } else if (!strcmp(line, "save5") && !current.armed && !current.legs &&
             current.aligning < 0 && leveled && state.wheelsAligned && state.jogMask==3 &&
             state.wheel[0].aligned && state.wheel[1].aligned && state.pcaReady &&
             neutral && channels[4]>=120 && channels[4]<400 && zeroed &&
             encodersFresh(state,now) && !digitalRead(drivePins[0].enable) &&
             !digitalRead(drivePins[1].enable)) {
    Profile p{profileVersion,{state.wheel[0].electricalZero,state.wheel[1].electricalZero},
              level,{state.wheel[0].direction,state.wheel[1].direction},5};
    if (validProfile(p) && profileIO(p,true)) {
      runChannel = 5;
      gate = {};
      Serial.println("Saved CH5 profile");
    } else Serial.println("Profile rejected");
  } else if (!strcmp(line, "forget") && !current.armed && !current.legs && current.aligning < 0) {
    Profile empty{};
    runChannel = 0;
    gate = {};
    if (!profileIO(empty,true)) Serial.println("NVS clear failed");
  } else if (!strcmp(line, "legs") && serviceReady && state.pcaReady && neutral && upright &&
             stick(2) == 0 && stick(3) == 0 && zeroed && !current.armed && !current.legs && current.aligning < 0) {
    uint16_t pulses[4];
    if (legPulses(v8::legHomeMm, 0, pulses, legTrimDeg)) {
      portENTER_CRITICAL(&stateLock);
      if (command.generation == current.generation) {
        command.height = v8::legHomeMm;
        command.roll = 0;
        memcpy(command.trim, legTrimDeg, sizeof(legTrimDeg));
        command.updatedAt = now;
        command.legs = true;
        stopReason = "legs enabled";
      }
      portEXIT_CRITICAL(&stateLock);
    } else {
      Serial.println("Leg calibration missing or target outside range.");
    }
  } else if (*line) {
    Serial.println("Unavailable. Commands: zero, align, jog1, jog2, trim, legs, level, save5, forget, stop.");
  }
}

void receiveConsole() {
  static char line[20];
  static size_t length = 0;
  static bool overflow = false;
  for (unsigned i = 0; i < 24 && Serial.available(); ++i) {
    const char ch = Serial.read();
    if (ch == '\r' || ch == '\n') {
      if (!overflow && length) {
        line[length] = '\0';
        handleCommand(line, readFeedback());
        length = 0;
        return;
      }
      length = 0;
      overflow = false;
    } else if (length < sizeof(line) - 1) {
      line[length++] = ch;
    } else {
      overflow = true;
    }
  }
}

// Check PWM at the MCU pads before the tasks start. EN stays low throughout.
int padDuty[6] = {};
void checkPwmPads(Wheel& w) {
  const auto& pins = drivePins[w.index];
  if (!w.driver.initialized || digitalRead(pins.enable)) return;
  const int phase[] = {pins.in1, pins.in2, pins.in3};
  for (int pin : phase) gpio_ll_input_enable(&GPIO, gpio_num_t(pin));
  const float half = v8::motorSupplyVolts * 0.5f;
  w.driver.setPwm(half, half, half);
  delay(1);
  uint32_t high[3] = {}, samples = 0;
  const uint32_t start = micros();
  while (micros() - start < 2000) {
    const uint32_t levels = GPIO.in;
    for (int j = 0; j < 3; ++j) high[j] += (levels >> phase[j]) & 1;
    ++samples;
  }
  w.driver.setPwm(0, 0, 0);
  for (int j = 0; j < 3; ++j)
    padDuty[3*w.index+j] = samples ? int(100 * high[j] / samples) : -1;
}

void sendTelemetry(const Feedback& state) {
  static char buffer[1536];
  static size_t offset = 0, size = 0;
  static uint32_t previous = 0, previousCycles[2]{};
  // Keep the large floating-point formatter off the balance path. Finish
  // any existing line without blocking, then rely on the RAM trace.
  const Command live = readCommand();
  if (offset == size && (live.starting || live.armed)) return;
  const uint32_t now = micros();
  if (offset == size && dumpIndex < dumpEnd) {
    const auto& p = history[dumpIndex++ % traceSize];
    size = snprintf(buffer,sizeof(buffer),"T,%lu,%.3f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f\n",
                    (unsigned long)p.us,p.angle,p.rate,p.right,p.left,p.tilt,p.drive,p.trim);
    offset = 0;
  } else if (offset == size && now - previous >= 1000000) {
    portENTER_CRITICAL(&stateLock);
    const char* reason = stopReason;
    portEXIT_CRITICAL(&stateLock);
    const auto& r = state.wheel[0].spin;
    const auto& l = state.wheel[1].spin;
    const float elapsed = (now - previous) * 1.0e-6f;
    size = snprintf(buffer, sizeof(buffer),
        "%s RC=%d zero=%d/%u pitch=%.2f rate=%.1f wheels=%.1f,%.1f aligned=%d%d "
        "FOC_Hz=%.0f,%.0f missed=%lu,%lu gap_us=%lu,%lu encoder_err=%lu,%lu "
        "imu_age_us=%lu,%lu,%lu gyro_y=%.1f,%.1f,%.1f imu_err=%lu,%lu,%lu "
        "run=%d,%d,%d,%d,%d mask=%u level=%.2f target=%.2f,%.2f out=%.2f,%.2f recover=%lu,%lu "
        "rpmR=%u,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f rpmL=%u,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.2f "
        "pca_oe=%d boost=%d recovery=%d fmt_us=%lu step_us=%lu skips=%lu trial=%d frames=%lu pace=%.0f lead=%d home=%d pose=%.2f,%.2f held=%lu checks3=%lu pitch_missed=%lu response_us=%lu apply_us=%lu,%lu "
        "rx=%u,%u A_Hz=%lu ch=%d,%d,%d,%d,%d,%d,%d ext=%d,%d,%d,%d,%d,%d,%d,%d,%d ready=%d%d faultN=%d%d EN=%d%d "
        "dir=%d,%d sweep=%.2f,%.2f return=%.2f,%.2f el0=%.3f,%.3f jog=%.2f,%.2f onset=%.2f,%.2f raw=%.2f,%.2f peak=%.2f,%.2f span=%.2f,%.2f imu_max_us=%lu,%lu,%lu id3=%d aux=%lu,%lu,%lu retry=%lu,%lu load_retry=%lu,%lu pitch_skip=%lu,%lu imu_rc=%d,%d,%d fail_us=%lu,%lu encA=%lu,%lu,%d,%02x sampleA=%lu,%lu,%lu,%lu sampleB=%lu,%lu,%lu,%lu diagB=%u,%u,%lu,%lu,%d,%lu stale=%u,%X boot_pwm=%d,%d,%d,%d,%d,%d\n",
        reason, rcValid, zeroed, zeroCount, pitch, pitchRate,
        state.wheel[0].speed, state.wheel[1].speed, state.wheel[0].aligned, state.wheel[1].aligned,
        (state.wheel[0].cycles - previousCycles[0]) / elapsed,
        (state.wheel[1].cycles - previousCycles[1]) / elapsed,
        (unsigned long)state.wheel[0].missed, (unsigned long)state.wheel[1].missed,
        (unsigned long)state.wheel[0].maxGap, (unsigned long)state.wheel[1].maxGap,
        (unsigned long)state.wheel[0].errors, (unsigned long)state.wheel[1].errors,
        (unsigned long)(now - state.imu[0].timestamp), (unsigned long)(now - state.imu[1].timestamp),
        (unsigned long)(now - state.imu[2].timestamp), state.imu[0].gy, state.imu[1].gy, state.imu[2].gy,
        (unsigned long)state.imuErrors[0], (unsigned long)state.imuErrors[1], (unsigned long)state.imuErrors[2],
        runChannel,gate.ready,live.starting,live.armed,heightLive && live.armed,
        unsigned(state.jogMask),level,controller.target,controller.tilt,live.armed?live.volts[0]:0.f,
        live.armed?live.volts[1]:0.f,(unsigned long)state.recoveries[0],(unsigned long)state.recoveries[1],
        r.complete,r.rpm[0],r.rpm[1],r.rpm[2],r.rpm[3],r.rpm[4],r.peak,r.acceleration,r.volts,
        l.complete,l.rpm[0],l.rpm[1],l.rpm[2],l.rpm[3],l.rpm[4],l.peak,l.acceleration,l.volts,
        digitalRead(v8::pcaOe),trial && trialBoost,trial && trialRecovery,
        (unsigned long)maxFormatUs,(unsigned long)maxStepGapUs,(unsigned long)balanceSkips,
        trial,(unsigned long)recorded,speedLimit, live.lead, live.benchHome && live.homeAt && !digitalRead(v8::pcaOe) && now-live.homeAt>=1000000 && now-live.homeAt<95000000,
        live.height, live.roll, (unsigned long)state.held, (unsigned long)state.checks3,
        (unsigned long)(state.primaryMissed + controlMissed), (unsigned long)maxResponse,
        (unsigned long)state.wheel[0].maxApply, (unsigned long)state.wheel[1].maxApply,
        unsigned(rcFrames), unsigned(rcErrors), (unsigned long)state.busAHz, channels[0], channels[1], channels[2], channels[3],
        channels[4], channels[5], channels[6], channels[7],channels[8],channels[9],
        channels[10],channels[11],channels[12],channels[13],channels[14],channels[15],state.wheel[0].ready, state.wheel[1].ready,
        digitalRead(drivePins[0].fault),digitalRead(drivePins[1].fault),
        digitalRead(drivePins[0].enable),digitalRead(drivePins[1].enable),
        state.wheel[0].direction,state.wheel[1].direction,state.wheel[0].sweep,state.wheel[1].sweep,
        state.wheel[0].residual,state.wheel[1].residual,state.wheel[0].electricalZero,state.wheel[1].electricalZero,
        state.wheel[0].jogDeg,state.wheel[1].jogDeg, state.wheel[0].onsetVolts, state.wheel[1].onsetVolts,
        state.wheel[0].rawDeg, state.wheel[1].rawDeg, state.wheel[0].peakDeg, state.wheel[1].peakDeg, state.wheel[0].spanDeg, state.wheel[1].spanDeg,
        (unsigned long)state.maxImuUs[0], (unsigned long)state.maxImuUs[1], (unsigned long)state.maxImuUs[2],
        state.imu3Id, (unsigned long)state.auxReads, (unsigned long)state.auxFailures,
        (unsigned long)state.auxMaxUs, (unsigned long)state.auxRetries, (unsigned long)state.auxRecovered,
        (unsigned long)state.loadRetries, (unsigned long)state.loadRecovered,
        (unsigned long)state.primaryMissed, (unsigned long)controlMissed, state.imuCode[0],state.imuCode[1],state.imuCode[2],
        (unsigned long)state.imuFailedUs[0], (unsigned long)state.imuFailedUs[1],
        (unsigned long)state.wheel[0].reads, (unsigned long)state.wheel[0].longestUs,
        state.wheel[0].encoderError, unsigned(state.wheel[0].initialMagnet),
        (unsigned long)state.probe[0].reads, (unsigned long)state.probe[0].firstErrors,
        (unsigned long)state.probe[0].failed, (unsigned long)state.probe[0].maxUs,
        (unsigned long)state.probe[1].reads, (unsigned long)state.probe[1].firstErrors,
        (unsigned long)state.probe[1].failed, (unsigned long)state.probe[1].maxUs,
        unsigned(state.extraBytes), unsigned(state.shiftUs), (unsigned long)state.extraB.reads,
        (unsigned long)state.extraB.failed, state.extraCode, (unsigned long)state.extraB.maxUs,
        unsigned(state.staleBus), unsigned(state.lineLevels),
        padDuty[0],padDuty[1],padDuty[2],padDuty[3],padDuty[4],padDuty[5]);
    size = min(size, sizeof(buffer) - 1);
    maxFormatUs = max(maxFormatUs, uint32_t(micros()-now));
    offset = 0;
    previous = now;
    for (unsigned i = 0; i < 2; ++i) previousCycles[i] = state.wheel[i].cycles;
  }
  const size_t writable = max(0, Serial.availableForWrite());
  const size_t count = min(size - offset, writable);
  if (count) offset += Serial.write(reinterpret_cast<const uint8_t*>(buffer + offset), count);
}

#ifdef S3_SHADOW
#include "s3_shadow.inc"
#else
bool rideLevelIO(ride::Level& ref, bool write) {
  nvs_handle_t h;
  if(nvs_open("wheel9",write?NVS_READWRITE:NVS_READONLY,&h)!=ESP_OK) return false;
  size_t size=sizeof(ref);
  bool ok=write ? ref.valid() && nvs_set_blob(h,"imu2level_v1",&ref,size)==ESP_OK &&
                  nvs_commit(h)==ESP_OK :
                  nvs_get_blob(h,"imu2level_v1",&ref,&size)==ESP_OK && size==sizeof(ref) && ref.valid();
  nvs_close(h);
  return ok;
}
#ifdef RIDE_104
#include "ride_104.inc"
#else
#include "s3_ride.inc"
#endif
#ifdef MOTOR_CAPTURE
#include "motor_capture.inc"
#endif
#endif
} // namespace

void setup() {
#ifdef S3_POLICY
  shadowStart = micros();
  policyTask = xTaskGetCurrentTaskHandle();
#endif
  memcpy(legTrimDeg, v8::defaultLegTrimDeg, sizeof(legTrimDeg));
  for (const auto& pins : drivePins) {
    digitalWrite(pins.enable, LOW);
    pinMode(pins.enable, OUTPUT);
    pinMode(pins.fault, INPUT);
  }
  digitalWrite(v8::pcaOe, HIGH);
  pinMode(v8::pcaOe, OUTPUT);
#if defined(S50_TRACE) || defined(TRACE_104)
  Serial.setTxBufferSize(4096);
  Serial.begin(921600);
#else
  Serial.begin(115200);
#endif
  if (profileIO(bootProfile,false) && validProfile(bootProfile)) {
    runChannel = bootProfile.channel;
    level = bootProfile.level;
  } else bootProfile = {};
#ifndef S3_SHADOW
  // Last documented bidirectional fit for this chassis (docs/wheel-bench.md).
  if(!validProfile(bootProfile))
    bootProfile={profileVersion,{5.969f,2.341f},0.f,{1,1},5};
  runChannel=5;
#endif
  receiver.Begin(v8::sbusRx, -1);
  if (!Wire.begin(v8::i2cA_Sda, v8::i2cA_Scl, v8::i2cHz) ||
      !Wire1.begin(v8::i2cB_Sda, v8::i2cB_Scl, v8::i2cHz)) {
    stopOutputs("I2C initialization failed");
    return;
  }
  Wire.setTimeOut(2);
  Wire1.setTimeOut(2);
  // SimpleFOC allocates PWM peripherals from a shared pool during init.
  for (auto& wheel : wheels) {
    wheel.driver.voltage_power_supply = v8::motorSupplyVolts;
    wheel.driver.voltage_limit = v8::motorSupplyVolts;
    wheel.driver.init();
  }
  for (auto& wheel : wheels) checkPwmPads(wheel);
  esp_timer_create_args_t timer{};
  timer.callback = notifyBusTasks;
  timer.name = "v8-foc";
  serviceReady = xTaskCreatePinnedToCore(busTask, "I2C-A", 4096, &wheels[0], 3, &workers[0], 0) == pdPASS &&
                 xTaskCreatePinnedToCore(busTask, "I2C-B", 4096, &wheels[1], 3, &workers[1], 1) == pdPASS &&
                 esp_timer_create(&timer, &focClock) == ESP_OK &&
                 esp_timer_start_periodic(focClock, v8::focPeriodUs) == ESP_OK;
  if (!serviceReady) stopOutputs("control scheduler initialization failed");
}

void loop() {
#ifdef MOTOR_CAPTURE
  motorCaptureLoop();
#elif defined(S3_SHADOW)
  shadowLoop();
#else
  rideLoop();
#endif
}
