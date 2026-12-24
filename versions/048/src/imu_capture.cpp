// USB bench only. No motor/servo initialization or NVS writes.
#include "v8_imu.h"

struct Probe {
  TwoWire& bus;
  uint8_t address;
  bool ready;
};
Probe probes[] = {{Wire,v8::imu1,false},{Wire1,v8::imu2,false},{Wire,v8::imu3,false}};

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
  for (auto& p : probes) p.ready = initializeImu(p.bus,p.address);
  delay(100);
}

void loop() {
  static uint32_t next = 0, frame = 0;
  if (int32_t(micros()-next)<0) { delay(1); return; }
  next = frame ? next+5000 : micros()+5000;
  ++frame;
  for (int i=0;i<3;++i) {
    auto& p = probes[i];
    if (!p.ready) {
      if (frame%200==0) Serial.printf("missing,%d\n",i+1);
      continue;
    }
    uint8_t data[14];
    uint32_t start=micros();
    if (!readRegisters(p.bus,p.address,0x3B,data,sizeof(data))) {
      Serial.printf("error,%d,%lu\n",i+1,(unsigned long)frame);
      continue;
    }
    auto raw = [&](int k){ return int16_t(data[k]*256 + data[k+1]); };
    Serial.printf("%lu,%d,%lu,%lu,%d,%d,%d,%d,%d,%d,%d\n",
      (unsigned long)frame,i+1,(unsigned long)start,(unsigned long)micros(),
      raw(0),raw(2),raw(4),raw(6),raw(8),raw(10),raw(12));
  }
}
