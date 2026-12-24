#pragma once

#include <Arduino.h>
#include <Wire.h>
#include "v8_config.h"

#include <esp32-hal-i2c.h>

// One owner per bus, only Wire and Wire1. Use the same repeated START as
// TwoWire::requestFrom, without its synchronous UART error print and TX flush.
inline bool readRegisters(TwoWire& bus, uint8_t address, uint8_t reg, uint8_t* bytes,
                          size_t size, esp_err_t* result = nullptr) {
  size_t count = 0;
  const esp_err_t error = i2cWriteReadNonStop(&bus == &Wire ? 0 : 1, address, &reg, 1,
                                             bytes, size, bus.getTimeOut(), &count);
  if (result) *result = error;
  return error == ESP_OK && count == size;
}

inline bool writeRegister(TwoWire& bus, uint8_t address, uint8_t reg, uint8_t value) {
  bus.beginTransmission(address);
  bus.write(reg);
  bus.write(value);
  return bus.endTransmission() == 0;
}

struct ImuSample {
  float ax, ay, az;
  float gx, gy, gz;
  uint32_t timestamp;
};

inline bool initializeImu(TwoWire& bus, uint8_t address) {
  uint8_t id;
  return readRegisters(bus, address, 0x75, &id, 1) && id == 0x68 &&
         writeRegister(bus, address, 0x6B, 0x01) && // Wake, gyro PLL clock
         writeRegister(bus, address, 0x1A, 0x02) && // DLPF around 94 Hz
         writeRegister(bus, address, 0x19, 0x00) &&
         writeRegister(bus, address, 0x1B, 0x08) && // ±500 deg/s
         writeRegister(bus, address, 0x1C, 0x08);   // ±4 g
}

inline bool readImu(TwoWire& bus, uint8_t address, ImuSample& measurement, esp_err_t* result = nullptr) {
  uint8_t bytes[14];
  if (!readRegisters(bus, address, 0x3B, bytes, sizeof(bytes), result)) return false;
  const auto signedSample = [&](unsigned index) {
    return static_cast<int16_t>((uint16_t(bytes[index]) << 8) | bytes[index + 1]);
  };
  measurement = {signedSample(0) / 8192.0f, signedSample(2) / 8192.0f, signedSample(4) / 8192.0f,
                 signedSample(8) / 65.5f, signedSample(10) / 65.5f, signedSample(12) / 65.5f, micros()};
  return true;
}
