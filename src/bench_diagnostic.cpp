#include <Arduino.h>
#include <Wire.h>

#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
#include "sbus.h"
#endif
#ifdef DIAGNOSTIC_SINGLE
#include "v8_imu.h"
#ifdef DIAGNOSTIC_MOUNTED
#include "v8_legs.h"
#endif
#endif

namespace {
constexpr uint32_t i2cClock = 100000;
constexpr uint32_t reportIntervalMs = 200;
uint32_t lastReportMs = 0;

#ifdef DIAGNOSTIC_SINGLE
// !Cn centers, !Tn deflects once, !Rn repeats three times (n=0..3, LF terminated).
// Only for a detached, unloaded servo.
// Any byte during output cancels the test.
uint32_t centerStarted;
bool centering = false;
bool testing = false;
bool repeating = false;
uint8_t testChannel, lastStep;

void stopCenter() {
  digitalWrite(v8::pcaOe, HIGH);
  centering = false;
  const bool off = writeRegister(Wire1, v8::pca, 0xFD, 0x10);
  Serial.println(off ? "center off" : "center OE high, PCA clear failed");
}

bool preparePca() {
  digitalWrite(v8::pcaOe, HIGH);
  constexpr auto addr = v8::pca;
  if (!writeRegister(Wire1, addr, 0x00, 0x30) ||
      !writeRegister(Wire1, addr, 0xFE, 121) ||
      !writeRegister(Wire1, addr, 0x01, 0x04) ||
      !writeRegister(Wire1, addr, 0xFD, 0x10) ||
      !writeRegister(Wire1, addr, 0x00, 0x20)) return false;
  delay(1);
  uint8_t mode[2], prescale;
  if (!readRegisters(Wire1, addr, 0, mode, 2) || (mode[0] & 0x70) != 0x20 ||
      mode[1] != 0x04 || !readRegisters(Wire1, addr, 0xFE, &prescale, 1) ||
      prescale != 121) return false;
  return !(mode[0] & 0x80) || writeRegister(Wire1, addr, 0, 0xA0);
}

#ifdef DIAGNOSTIC_MOUNTED
// Suspended pair only. !Jcnn targets PCA channel c, nn ticks from 311.
// LF horizontal observed at 257 with LR held at 281.
// !F00..!F24 subtracts up to 24 more ticks, leaving LR at 281.
constexpr unsigned maxFrontTrim = 24;
// !Vcttt approaches an absolute vertical trial count with the companion held at 311.
bool horizontal = false;
bool vertical = false;
constexpr int centerTicks = 311;
// Nominal 4.88 us/tick. V covers 900..2100 us, W explicitly requests
// the wide-pulse variant. Neither changes the main firmware's leg limits.
constexpr int minTrialTicks = 185, maxTrialTicks = 430;
constexpr int minWideTicks = 103, maxWideTicks = 512;
bool wideTrial = false;
static_assert(centerTicks - minWideTicks < 256 && maxWideTicks - centerTicks < 256,
              "trial distance must fit in finalPhase");
bool trialTicksValid(int ticks) {
  return wideTrial ? ticks >= minWideTicks && ticks <= maxWideTicks :
                     ticks >= minTrialTicks && ticks <= maxTrialTicks;
}
uint8_t finalPhase = 62;
uint8_t referenceChannel = 0;
constexpr uint8_t maxTravel[] = {56, 60, 72, 92};
// Companion travel toward ~45 degrees, indexed by the channel being measured.
constexpr uint8_t supportTravel[] = {30, 26, 10, 15};
bool writeReference(unsigned phase) {
  if (referenceChannel > 3 || phase > finalPhase ||
      (!vertical && finalPhase > 30 + maxTravel[referenceChannel])) return false;
  uint8_t block[16] = {};
  for (unsigned ch = 0; ch < 4; ++ch) {
    if (ch / 2 != referenceChannel / 2) {
      block[4 * ch + 3] = 16;
      continue;
    }
    const int support = (supportTravel[referenceChannel] * (phase < 30 ? phase : 30) + 15) / 30;
    const int delta = vertical ? (ch == referenceChannel ? int(phase) : 0) :
                      (ch == referenceChannel ? (phase > 30 ? 30 - int(phase) : 0) : support);
    const int ticks = centerTicks + delta * v8::angleSignByLeg[v8::legIndexByChannel[ch]];
    if (!trialTicksValid(ticks)) return false;
    block[4 * ch + 2] = uint8_t(ticks);
    block[4 * ch + 3] = uint8_t(ticks >> 8);
  }
  Wire1.beginTransmission(v8::pca);
  Wire1.write(uint8_t(6));
  Wire1.write(block, sizeof(block));
  if (Wire1.endTransmission()) return false;
  uint8_t check[16];
  return readRegisters(Wire1, v8::pca, 6, check, sizeof(check)) &&
         !memcmp(check, block, sizeof(check));
}
// !N4 goes to calibrated home. The old estimated !B correction is retired.
// !H4 and !L4 retain the original uncorrected reference for comparisons.
bool calibratedHome = false;
uint8_t sweep = 0;
LegMotion benchMotion;
uint32_t nextFrameMs;
unsigned sweepFrame;
bool writeSweep() {
  // Each segment allows 1 s to move and at least 1 s to observe.
  constexpr float heights[] = {85, 100, 135, 100};
  constexpr float rolls[] = {10, 0, -10, 0};
  const unsigned part = sweepFrame / 110;
  if (part >= 4) return false;
  uint16_t us[4];
  if (!benchMotion.advance(sweep == 1 ? heights[part] : v8::legHomeMm,
                           sweep == 2 ? rolls[part] : 0, us)) return false;
  uint8_t block[16] = {}, check[16];
  for (unsigned ch = 0; ch < 4; ++ch) {
    const uint16_t ticks = v8::pulseTicks(us[v8::legIndexByChannel[ch]]);
    if (!trialTicksValid(ticks)) return false;
    block[ch*4+2] = uint8_t(ticks);
    block[ch*4+3] = uint8_t(ticks >> 8);
  }
  Wire1.beginTransmission(v8::pca);
  Wire1.write(uint8_t(6));
  Wire1.write(block, sizeof(block));
  if (Wire1.endTransmission() || !readRegisters(Wire1, v8::pca, 6, check, sizeof(check)) ||
      memcmp(check, block, sizeof(check))) return false;
  if (sweepFrame % 110 == 65) {
    Serial.printf("sweep %u commanded_mm %.2f %.2f ticks %u %u %u %u\n", part,
      benchMotion.left.position, benchMotion.right.position,
      check[2]+256*check[3], check[6]+256*check[7],
      check[10]+256*check[11], check[14]+256*check[15]);
  }
  ++sweepFrame;
  return true;
}
bool writeMounted(uint8_t step, uint8_t progress = 0) {
  if (step > 2 || progress > 16 || (step && progress)) return false;
  uint16_t us[4] = {};
  if (progress && !legPulses(v8::legHomeMm, 0, us)) return false;
  uint8_t block[16] = {};
  for (unsigned ch = 0; ch < 4; ++ch) {
    const unsigned leg = v8::legIndexByChannel[ch];
    const int sign = v8::angleSignByLeg[leg];
    const int delta = progress ? int(v8::pulseTicks(us[leg])) - centerTicks : 0;
    if (abs(delta) > 42) return false;
    const uint16_t ticks = centerTicks + sign * step + lroundf(delta * progress / 16.0f);
    block[ch * 4 + 2] = uint8_t(ticks);
    block[ch * 4 + 3] = uint8_t(ticks >> 8);
  }
  Wire1.beginTransmission(v8::pca);
  Wire1.write(uint8_t(6));
  Wire1.write(block, sizeof(block));
  if (Wire1.endTransmission()) return false;
  uint8_t check[16];
  return readRegisters(Wire1, v8::pca, 6, check, sizeof(check)) &&
         !memcmp(check, block, sizeof(check));
}

bool prepareMounted() {
  if (!preparePca() || !((horizontal || vertical) ? writeReference(0) : writeMounted(0))) return false;
  for (unsigned ch = 4; ch < 16; ++ch) {
    uint8_t off;
    if (!readRegisters(Wire1, v8::pca, 9 + 4 * ch, &off, 1) || !(off & 0x10)) return false;
  }
  return true;
}
#else
bool prepareCenter(uint8_t channel) {
  if (channel > 3 || !preparePca()) return false;
  constexpr auto addr = v8::pca;
  // At nominal 25 MHz, 311 ticks at prescale 121 give 1517.68 us.
  const uint8_t pulse[] = {0, 0, 0x37, 1};
  Wire1.beginTransmission(addr);
  Wire1.write(uint8_t(6 + 4 * channel));
  Wire1.write(pulse, sizeof(pulse));
  if (Wire1.endTransmission()) return false;
  for (uint8_t i = 0; i < 16; ++i) {
    uint8_t data[4];
    if (!readRegisters(Wire1, addr, 6 + 4 * i, data, sizeof(data))) return false;
    if (i == channel ? memcmp(data, pulse, 4) != 0 : !(data[3] & 0x10)) return false;
  }
  return true;
}
#endif

bool centerCommand(int key) {
  static char buf[6];
  static unsigned used = 0;
  static uint32_t start;
  if (used && millis() - start > 1000) used = 0;
  if (!used && key != '!') return false;
  if (!used) start = millis();
  if (key == '\n') {
#ifdef DIAGNOSTIC_MOUNTED
    sweep = used == 3 && buf[1] == 'S' && (buf[2] == '1' || buf[2] == '2') ? buf[2]-'0' : 0;
    calibratedHome = sweep || (used == 3 && buf[1] == 'N' && buf[2] == '4');
    const bool digits = used == 4 && buf[1] == 'F' && buf[2] >= '0' && buf[2] <= '9' &&
                        buf[3] >= '0' && buf[3] <= '9';
    const unsigned extra = digits ? (buf[2] - '0') * 10 + (buf[3] - '0') : 0;
    const bool adjusted = digits && extra <= maxFrontTrim;
    horizontal = adjusted || (used == 3 && buf[1] == 'F' && buf[2] == '0');
    finalPhase = adjusted ? 62 + extra : 62;
    referenceChannel = 0;
    if (used == 5 && buf[1] == 'J' && buf[2] >= '0' && buf[2] <= '3' &&
        buf[3] >= '0' && buf[3] <= '9' && buf[4] >= '0' && buf[4] <= '9') {
      referenceChannel = buf[2] - '0';
      const unsigned travel = (buf[3] - '0') * 10 + (buf[4] - '0');
      horizontal = travel > 0 && travel <= maxTravel[referenceChannel];
      if (horizontal) finalPhase = 30 + travel;
    }
    vertical = false;
    wideTrial = used == 6 && buf[1] == 'W';
    if (used == 6 && (buf[1] == 'V' || wideTrial) && buf[2] >= '0' && buf[2] <= '3' &&
        buf[3] >= '0' && buf[3] <= '9' && buf[4] >= '0' && buf[4] <= '9' &&
        buf[5] >= '0' && buf[5] <= '9') {
      referenceChannel = buf[2] - '0';
      const int ticks = 100 * (buf[3]-'0') + 10 * (buf[4]-'0') + buf[5]-'0';
      const int distance = (ticks - centerTicks) * v8::angleSignByLeg[v8::legIndexByChannel[referenceChannel]];
      vertical = trialTicksValid(ticks) && distance > 0;
      if (vertical) finalPhase = distance;
    }
    const bool valid = vertical || horizontal || calibratedHome || (used == 3 && (buf[1] == 'H' || buf[1] == 'L') && buf[2] == '4');
    used = 0;
    if (valid && prepareMounted()) {
      testing = buf[1] == 'L';
      if (sweep) {
        benchMotion = LegMotion{};
        nextFrameMs = 1200;
        sweepFrame = 0;
      }
      lastStep = 0;
      centerStarted = millis();
      centering = true;
      digitalWrite(v8::pcaOe, LOW);
      Serial.printf("mounted %c start\n", buf[1]);
    } else stopCenter();
#else
    const bool valid = used == 3 && (buf[1] == 'C' || buf[1] == 'T' || buf[1] == 'R') &&
                       buf[2] >= '0' && buf[2] <= '3';
    used = 0;
    if (valid && prepareCenter(buf[2] - '0')) {
      centerStarted = millis();
      repeating = buf[1] == 'R';
      testing = repeating || buf[1] == 'T';
      testChannel = buf[2] - '0';
      lastStep = 0;
      centering = true;
      digitalWrite(v8::pcaOe, LOW);
      if (testing) Serial.printf("test CH%c start\n", buf[2]);
      else Serial.printf("center CH%c nominal 1520us for 10s\n", buf[2]);
    } else {
      stopCenter();
    }
#endif
  } else if (used < sizeof(buf)) buf[used++] = key;
  else used = 0;
  return true;
}

void scanBus(TwoWire& bus, char name, int sdaPin, int sclPin) {
  Serial.printf("scan %c SDA=%d SCL=%d addresses", name, digitalRead(sdaPin), digitalRead(sclPin));
  for (uint8_t addr = 8; addr < 120; ++addr) {
    bus.beginTransmission(addr);
    if (bus.endTransmission() == 0) Serial.printf(" 0x%02X", addr);
  }
  Serial.println();
}


void configureFocInputs(const v8::WheelPins& pins) {
  pinMode(pins.in1, INPUT);
  pinMode(pins.in2, INPUT);
  pinMode(pins.in3, INPUT);
  digitalWrite(pins.enable, LOW);
  pinMode(pins.enable, OUTPUT);
  pinMode(pins.fault, INPUT); // The driver or wiring supplies the verified 3.3 V pull-up.
}
#endif

#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
#ifdef DIAGNOSTIC_SINGLE
constexpr int sda = v8::i2cA_Sda;
constexpr int scl = v8::i2cA_Scl;
constexpr int receiverPin = v8::sbusRx;
#else
constexpr int sda = 10;
constexpr int scl = 11;
constexpr int receiverPin = 35;
#endif
bfs::SbusRx sbus(&Serial2);
uint32_t sbusFrames = 0;
uint32_t sbusFaults = 0;
uint32_t lastSbusMs = 0;
#ifdef DIAGNOSTIC_SINGLE
struct ImuProbe {
  const char* label;
  TwoWire& bus;
  uint8_t address;
  bool ready;
};

ImuProbe imus[] = {
    {"imu1", Wire, v8::imu1, false},
    {"imu2", Wire1, v8::imu2, false},
    {"imu3", Wire, v8::imu3, false},
};

void inspectImu(ImuProbe& imu) {
  uint8_t value;
  if (!readRegisters(imu.bus, imu.address, 0x75, &value, 1)) return;
  Serial.printf("probe %s id=%02X", imu.label, value);
  for (uint8_t reg : {0x6B, 0x6C, 0x1A, 0x1B, 0x1C, 0x3A}) {
    if (readRegisters(imu.bus, imu.address, reg, &value, 1)) Serial.printf(" %02X=%02X", reg, value);
    else Serial.printf(" %02X=ERR", reg);
  }
  uint8_t bytes[14];
  if (readRegisters(imu.bus, imu.address, 0x3B, bytes, sizeof(bytes))) {
    Serial.print(" burst=");
    for (uint8_t byte : bytes) Serial.printf("%02X", byte);
  }
  Serial.print(" single=");
  for (uint8_t reg = 0x3B; reg <= 0x48; ++reg) {
    if (readRegisters(imu.bus, imu.address, reg, &value, 1)) Serial.printf("%02X", value);
    else Serial.print("--");
  }
  Serial.println();
}
#else
uint8_t imuAddress = 0;
#endif
#else
constexpr int sda = 18;
constexpr int scl = 23;
#endif

#ifndef DIAGNOSTIC_SINGLE
// These are the UART pins of the archived two-controller setup.
#ifdef DIAGNOSTIC_UPPER
constexpr int linkRx = 21;
constexpr int linkTx = 20;
constexpr char outgoing[] = "DIAG_UPPER\n";
constexpr char incoming[] = "DIAG_LOWER\n";
#else
constexpr int linkRx = 4;
constexpr int linkTx = 16;
constexpr char outgoing[] = "DIAG_LOWER\n";
constexpr char incoming[] = "DIAG_UPPER\n";
#endif

uint32_t receivedFrames = 0;
uint32_t lastFrameMs = 0;
size_t incomingIndex = 0;
bool invalidLine = false;
#endif

#ifndef DIAGNOSTIC_SINGLE
bool readRegisters(TwoWire& bus, uint8_t address, uint8_t reg, uint8_t* data, size_t count) {
  bus.beginTransmission(address);
  bus.write(reg);
  if (bus.endTransmission(false) != 0 || bus.requestFrom(address, count) != count) {
    return false;
  }
  for (size_t i = 0; i < count; ++i) {
    data[i] = bus.read();
  }
  return true;
}

void receiveHeartbeat(uint32_t now) {
  for (int i = 0; i < 64 && Serial1.available(); ++i) {
    const char byte = Serial1.read();
    if (byte == '\n') {
      if (!invalidLine && incomingIndex == sizeof(incoming) - 2) {
        ++receivedFrames;
        lastFrameMs = now;
      }
      incomingIndex = 0;
      invalidLine = false;
    } else if (!invalidLine && incomingIndex < sizeof(incoming) - 2 &&
               byte == incoming[incomingIndex]) {
      ++incomingIndex;
    } else {
      invalidLine = true;
    }
  }
}
#endif

#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
#ifdef DIAGNOSTIC_SINGLE
void reportImu(ImuProbe& imu) {
  if (!imu.ready) {
    imu.ready = initializeImu(imu.bus, imu.address);
    Serial.printf(" %s=%s", imu.label, imu.ready ? "waking" : "unavailable");
    return;
  }
  ImuSample data;
  if (!readImu(imu.bus, imu.address, data)) {
    imu.ready = false;
    Serial.printf(" %s=read_error", imu.label);
    return;
  }
  const float pitch = v8::pitchSign * atan2f(data.ax, data.az) * RAD_TO_DEG - v8::pitchTrimDeg;
  Serial.printf(" %s=0x%02X g=%.3f,%.3f,%.3f dps=%.2f,%.2f,%.2f pitch=%.2f rate=%.2f",
                imu.label, imu.address, data.ax, data.ay, data.az, data.gx, data.gy, data.gz,
                pitch, -v8::pitchSign * data.gy);
}
#else
bool wakeImu(TwoWire& bus, uint8_t address) {
  uint8_t id;
  if (!readRegisters(bus, address, 0x75, &id, 1) || id != 0x68) {
    return false;
  }
  bus.beginTransmission(address);
  bus.write(0x6B); // PWR_MGMT_1
  bus.write(0);    // Clear SLEEP without changing the range registers.
  return bus.endTransmission() == 0;
}

int16_t readSignedWord(const uint8_t* bytes) {
  return static_cast<int16_t>((static_cast<uint16_t>(bytes[0]) << 8) | bytes[1]);
}

void reportImu(TwoWire& bus, uint8_t address, const char* label, bool ready) {
  uint8_t sample[14];
  if (ready && readRegisters(bus, address, 0x3B, sample, sizeof(sample))) {
    Serial.printf(" %s=0x%02X acc_raw=%d,%d,%d gyro_raw=%d,%d,%d", label, address,
                  readSignedWord(sample), readSignedWord(sample + 2), readSignedWord(sample + 4),
                  readSignedWord(sample + 8), readSignedWord(sample + 10), readSignedWord(sample + 12));
  } else {
    Serial.printf(" %s=unavailable", label);
  }
}

#endif
void reportSbus(uint32_t now) {
  Serial.printf(" sbus_frames=%lu sbus_faults=%lu", static_cast<unsigned long>(sbusFrames),
                static_cast<unsigned long>(sbusFaults));
  if (sbusFrames) {
    const auto channels = sbus.ch();
    Serial.printf(" sbus_age_ms=%lu ch1_4=%d,%d,%d,%d",
                  static_cast<unsigned long>(now - lastSbusMs),
                  channels[0], channels[1], channels[2], channels[3]);
  }
}
#endif

#ifndef DIAGNOSTIC_UPPER
void reportEncoder(TwoWire& bus, const char* label) {
  struct Rotation {
    int previous = -1;
    int32_t counts = 0;
  };
  static Rotation rotation[2];
  auto& wheel = rotation[&bus == &Wire ? 0 : 1];
  uint8_t status;
  uint8_t raw[2];
  uint8_t angle[2];
  if (!readRegisters(bus, 0x36, 0x0B, &status, 1) ||
      !readRegisters(bus, 0x36, 0x0C, raw, sizeof(raw)) ||
      !readRegisters(bus, 0x36, 0x0E, angle, sizeof(angle))) {
    Serial.printf(" %s=unavailable", label);
    wheel = Rotation{};
    return;
  }
  Serial.printf(" %s_raw=%d angle=%d MD=%d ML=%d MH=%d", label,
                ((raw[0] & 0x0F) << 8) | raw[1], ((angle[0] & 0x0F) << 8) | angle[1],
                (status >> 5) & 1, (status >> 4) & 1, (status >> 3) & 1);
  if ((status & 0x38) != 0x20) {
    wheel = Rotation{};
    return;
  }
  const int current = ((raw[0] & 0x0F) << 8) | raw[1];
  if (wheel.previous >= 0) {
    const int delta = (current - wheel.previous + 6144) % 4096 - 2048;
    wheel.counts += delta;
  }
  wheel.previous = current;
  Serial.printf(" travel_deg=%.1f", wheel.counts * (360.0f / 4096.0f));
}

void reportEncodersAndPca() {
  reportEncoder(Wire, "wire");
  reportEncoder(Wire1, "wire1");
#ifdef DIAGNOSTIC_SINGLE
  TwoWire& pcaBus = Wire1;
#else
  TwoWire& pcaBus = Wire;
#endif
  pcaBus.beginTransmission(0x40);
  Serial.printf(" pca9685_ack=%d", pcaBus.endTransmission() == 0);
}
#endif
} // namespace

void setup() {
#ifdef DIAGNOSTIC_SINGLE
  // OE is active-low. Keep PCA9685 outputs disabled during diagnostics.
  digitalWrite(v8::pcaOe, HIGH);
  pinMode(v8::pcaOe, OUTPUT);
  for (const auto& pins : v8::wheels) configureFocInputs(pins);
#endif
  Serial.begin(115200);
#ifndef DIAGNOSTIC_SINGLE
  Serial1.begin(115200, SERIAL_8N1, linkRx, linkTx);
#endif
  Wire.begin(sda, scl, i2cClock);
  Wire.setTimeOut(10);

#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
  sbus.Begin(receiverPin, -1);
#endif
#ifdef DIAGNOSTIC_UPPER
  if (wakeImu(Wire, 0x68)) {
    imuAddress = 0x68;
  } else if (wakeImu(Wire, 0x69)) {
    imuAddress = 0x69;
  }
#endif

#ifdef DIAGNOSTIC_SINGLE
  Wire1.begin(v8::i2cB_Sda, v8::i2cB_Scl, i2cClock);
  Wire1.setTimeOut(10);
  for (auto& imu : imus) {
    imu.ready = initializeImu(imu.bus, imu.address);
  }
#elif !defined(DIAGNOSTIC_UPPER)
  Wire1.begin(17, 5, i2cClock);
  Wire1.setTimeOut(10);
#endif
}

void loop() {
  const uint32_t now = millis();
#ifdef DIAGNOSTIC_SINGLE
  if (centering) {
    const uint32_t elapsed = now - centerStarted;
#ifdef DIAGNOSTIC_MOUNTED
    const uint32_t reachMs = vertical ? 600u : 1200u;
    if (Serial.available() || elapsed >= (sweep ? 10500u : (horizontal || vertical) ? reachMs + 2000u : calibratedHome ? 5000u : testing ? 2500u : 1000u)) {
      stopCenter();
      while (Serial.available()) Serial.read();
    } else if (sweep && elapsed >= 1200) {
      if (lastStep != 16 || (elapsed >= nextFrameMs && sweepFrame < 440 &&
          (elapsed - nextFrameMs > 15 || !writeSweep()))) {
        stopCenter();
        Serial.println("mounted failed");
      } else if (elapsed >= nextFrameMs && sweepFrame <= 440) {
        nextFrameMs += v8::legPeriodUs / 1000;
        if (sweepFrame == 440) {
          Serial.println("sweep verified 440");
          nextFrameMs = 10500;
        }
      }
    } else if (horizontal || vertical) {
      const uint8_t phase = elapsed >= reachMs ? finalPhase :
                            vertical ? elapsed * finalPhase / 600u :
                            elapsed < 500 ? elapsed * 30u / 500u :
                            elapsed < 600 ? 30 : 30 + (elapsed - 600) * (finalPhase - 30u) / 600u;
      if (phase != lastStep) {
        if (!writeReference(phase)) {
          stopCenter();
          Serial.println("mounted failed");
        } else {
          lastStep = phase;
          if (vertical && phase == finalPhase) Serial.printf("mounted V hold CH%u\n", referenceChannel);
          if (horizontal && (phase == 30 || phase == finalPhase)) Serial.printf("mounted F phase %u\n", phase);
        }
      }
    } else if (calibratedHome) {
      const uint8_t progress = elapsed >= 640 ? 16 : elapsed / 40;
      if (progress != lastStep) {
        if (!writeMounted(0, progress)) {
          stopCenter();
          Serial.println("mounted failed");
        } else {
          lastStep = progress;
          if (progress == 16) Serial.println("mounted N hold");
        }
      }
    } else if (testing) {
      const uint8_t step = elapsed < 500 || elapsed >= 2000 ? 0 :
                           (elapsed < 800 || elapsed >= 1700 ? 1 : 2);
      if (step != lastStep) {
        if (!writeMounted(step)) {
          stopCenter();
          Serial.println("mounted failed");
        } else {
          lastStep = step;
          Serial.printf("mounted step %u\n", step);
        }
      }
    }
#else
    if (Serial.available() || elapsed >= (testing && !repeating ? 5000u : 10000u)) {
      stopCenter();
      while (Serial.available()) Serial.read();
    } else if (testing) {
      // 311 -> 336 ticks (~1520 -> 1640 us) over 3 s, then 2 s at center.
      uint8_t step = elapsed < 3000 ? 1 + elapsed / 120 : 0;
      if (repeating) {
        // Three 3 s cycles: ramp out for 0.9 s, hold, return, rest at center.
        // 356 ticks max (~1737 us). Last second stays centered.
        const uint32_t phase = elapsed % 3000;
        step = elapsed >= 9000 || phase >= 1800 ? 0 :
               (phase < 900 ? 1 + phase / 20 : 45);
      }
      if (step != lastStep) {
        const uint8_t reg = 0x08 + 4 * testChannel;
        const uint8_t low = 0x37 + step;
        uint8_t check[2];
        if (!writeRegister(Wire1, v8::pca, reg, low) ||
            !readRegisters(Wire1, v8::pca, reg, check, 2) ||
            check[0] != low || check[1] != 1) {
          stopCenter();
          Serial.println("test failed");
          return;
        }
        lastStep = step;
        if (!step) Serial.printf("test CH%u returned\n", testChannel);
      }
    }
#endif
    delay(1);
    return;
  }
  if (Serial.available()) {
    const int key = Serial.read();
    if (centerCommand(key)) return;
    if (key == 'r') {
      for (auto& imu : imus) inspectImu(imu);
    }
    if (key == '?') {
      scanBus(Wire, 'A', v8::i2cA_Sda, v8::i2cA_Scl);
      scanBus(Wire1, 'B', v8::i2cB_Sda, v8::i2cB_Scl);
    }
    if (key == 'f' || key == 's') {
      const uint32_t frequency = key == 'f' ? v8::i2cHz : i2cClock;
      Wire.setClock(frequency);
      Wire1.setClock(frequency);
    }
  }
#endif
#ifndef DIAGNOSTIC_SINGLE
  receiveHeartbeat(now);
#endif
#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
  if (sbus.Read()) {
    ++sbusFrames;
    lastSbusMs = now;
    if (sbus.failsafe() || sbus.lost_frame()) {
      ++sbusFaults;
    }
  }
#endif

  if (now - lastReportMs < reportIntervalMs) {
    delay(1);
    return;
  }
  lastReportMs = now;
  Serial.printf("t_ms=%lu", static_cast<unsigned long>(now));
#ifndef DIAGNOSTIC_SINGLE
  Serial1.print(outgoing);
  Serial.printf(" uart_frames=%lu", static_cast<unsigned long>(receivedFrames));
  if (receivedFrames) {
    Serial.printf(" uart_age_ms=%lu", static_cast<unsigned long>(now - lastFrameMs));
  }
#endif
#if defined(DIAGNOSTIC_UPPER) || defined(DIAGNOSTIC_SINGLE)
#ifdef DIAGNOSTIC_SINGLE
  Serial.printf(" i2c=%lu,%lu", (unsigned long)Wire.getClock(), (unsigned long)Wire1.getClock());
  for (auto& imu : imus) reportImu(imu);
#else
  reportImu(Wire, imuAddress, "imu", imuAddress != 0);
#endif
  reportSbus(now);
#endif
#ifndef DIAGNOSTIC_UPPER
  reportEncodersAndPca();
#endif
#ifdef DIAGNOSTIC_SINGLE
  Serial.printf(" nFLT1=%d nFLT2=%d", digitalRead(v8::wheels[0].fault), digitalRead(v8::wheels[1].fault));
#endif
  Serial.println();
}
