#pragma once

#include <SimpleFOC.h>
#include "v8_imu.h"

class WheelEncoder : public Sensor {
 public:
  explicit WheelEncoder(TwoWire& bus) : bus_(bus) {}

  bool begin() {
    uint8_t status;
    if (!readRegisters(bus_, v8::encoder, 0x0B, &status, 1) || (status & 0x38) != 0x20) {
      return false;
    }
    magnetStatus = status;
    Sensor::init();
    return healthy;
  }

  bool healthy = false;
  bool magnetOk() {
    uint8_t status;
    return readRegisters(bus_, v8::encoder, 0x0B, &status, 1) && (status & 0x38) == 0x20;
  }
  uint32_t readFailures = 0, reads = 0, longestUs = 0;
  esp_err_t lastError = ESP_OK;
  uint8_t magnetStatus = 0;

 protected:
  float getSensorAngle() override {
    uint8_t raw[2];
    esp_err_t error;
    const uint32_t started = micros();
    for (unsigned attempt=0; attempt<3; ++attempt) {
      // RAW_ANGLE avoids ANGLE's hold at the 4095/0 boundary. The two
      // encoders on this chassis matched away from wrap in the COM7 sweep.
      healthy = readRegisters(bus_, v8::encoder, 0x0C, raw, sizeof(raw), &error);
      if (healthy || micros()-started>=400) break;
    }
    longestUs = max(longestUs, uint32_t(micros() - started));
    ++reads;
    if (!healthy) lastError = error;
    if (healthy) {
      lastAngle_ = (((raw[0] & 0xf) << 8) | raw[1]) * (TWO_PI / 4096.0f);
    } else {
      ++readFailures;
    }
    return lastAngle_;
  }

 private:
  TwoWire& bus_;
  float lastAngle_ = 0;
};

inline bool initializePca(TwoWire& bus) {
  constexpr uint8_t address = v8::pca;
  constexpr uint8_t mode2 = 0x06; // Push-pull, update on STOP, high impedance when /OE is HIGH
  if (!writeRegister(bus, address, 0x00, 0x30) || // Sleep with auto-increment
      !writeRegister(bus, address, 0xFE, 121) ||   // About 50 Hz at 25 MHz
      !writeRegister(bus, address, 0x01, mode2) ||
      !writeRegister(bus, address, 0xFD, 0x10) || // Clear stale PWM on all 16 channels
      !writeRegister(bus, address, 0x00, 0x20)) return false;
  delay(1);
  uint8_t modes[2];
  return readRegisters(bus, address, 0, modes, sizeof(modes)) &&
         (modes[0] & 0x70) == 0x20 && (modes[1] & 0x1F) == mode2 &&
         (!(modes[0] & 0x80) || writeRegister(bus, address, 0, 0xA0));
}

inline bool writeLegPulses(TwoWire& bus, const uint16_t* pulses) {
  bus.beginTransmission(v8::pca);
  bus.write(uint8_t(0x06));
  for (const uint8_t leg : v8::legIndexByChannel) {
    const uint16_t ticks = v8::pulseTicks(pulses[leg]);
    bus.write(uint8_t(0));
    bus.write(uint8_t(0));
    bus.write(uint8_t(ticks));
    bus.write(uint8_t(ticks >> 8));
  }
  return bus.endTransmission() == 0;
}
