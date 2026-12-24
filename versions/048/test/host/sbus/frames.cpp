// g++ -std=c++11 -DARDUINO -DESP32 -Itest/host/sbus -Ilib/SBUS test/host/sbus/frames.cpp lib/SBUS/sbus.cpp -o .pio/frames.exe
#include "sbus.h"
#include <cassert>
#include <cstdio>
int main(){
  HardwareSerial bus;
  bfs::SbusRx rx(&bus);
  bfs::SbusTx tx(&bus);
  std::array<int16_t,16> a{},b{};
  for(int i=0;i<16;i++){a[i]=i*133; b[i]=2047-i*93;}
  tx.ch(a);tx.Write();assert(rx.Read() && rx.ch()==a);
  tx.ch(b);tx.Write();assert(rx.Read() && rx.ch()==b);
  tx.ch(a);tx.Write();tx.ch(b);tx.failsafe(true);tx.Write();
  auto pending=bus.bytes;
  bus.bytes.resize(34);
  assert(rx.Read() && rx.ch()==a && !rx.failsafe());
  bus.bytes.insert(bus.bytes.end(),pending.begin()+34,pending.end());
  assert(rx.Read() && rx.ch()==b && rx.failsafe());
  tx.Write();bus.bytes.back()=1;assert(!rx.Read());
  for(int i=0;i<1000;i++){tx.Write();if(i)assert(rx.Read());else rx.Read();}
  puts("PASS SBUS");
}
