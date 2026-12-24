// USB-only AS5600 bench. No motor initialization or calibration writes.
#include "v8_imu.h"

void setup() {
  pinMode(v8::pcaOe, OUTPUT);
  digitalWrite(v8::pcaOe, HIGH);
  for (auto wheel : v8::wheels) {
    pinMode(wheel.enable, OUTPUT);
    digitalWrite(wheel.enable, LOW);
  }
  Serial.begin(460800);
  Wire.begin(v8::i2cA_Sda,v8::i2cA_Scl,v8::i2cHz);
  Wire1.begin(v8::i2cB_Sda,v8::i2cB_Scl,v8::i2cHz);
  delay(100);
}

struct Reading {
  uint32_t at;
  int angle, raw, status;
};

int angleAt(TwoWire& bus, uint8_t reg) {
  uint8_t data[2];
  if (!readRegisters(bus,v8::encoder,reg,data,2)) return -1;
  return ((data[0]&15)<<8)|data[1];
}

Reading sample(TwoWire& bus) {
  // Read the original ANGLE first, then RAW_ANGLE for comparison.
  Reading r;
  r.at=micros();
  r.angle=angleAt(bus,0x0E);
  r.raw=angleAt(bus,0x0C);
  uint8_t status;
  r.status=readRegisters(bus,v8::encoder,0x0B,&status,1) ? status : -1;
  return r;
}

void loop() {
  static uint32_t next=micros(), frame=0;
  if (int32_t(micros()-next)<0) { delayMicroseconds(30); return; }
  next+=2000;
  auto l=sample(Wire1);
  auto r=sample(Wire);
  if (int32_t(micros()-next)>0) next=micros()+2000;
  Serial.printf("%lu,%lu,%d,%d,%d,%lu,%d,%d,%d\n",
      (unsigned long)++frame,(unsigned long)l.at,l.angle,l.raw,l.status,
      (unsigned long)r.at,r.angle,r.raw,r.status);
}
