#pragma once
#include <cstdint>
#include <deque>
constexpr int SERIAL_8E2 = 1;
class HardwareSerial {
 public:
  std::deque<uint8_t> bytes;
  void begin(int,int,int,int,bool){}
  void flush(){}
  int available(){return bytes.size();}
  int read(){int b=bytes.front();bytes.pop_front();return b;}
  void write(const uint8_t* p,unsigned n){bytes.insert(bytes.end(),p,p+n);}
};
