#include "../../src/imu_guard.h"
#include <cassert>
struct Sample {float ax, az, gy; uint32_t timestamp;};
int main() {
  Sample a{0,1,0,1000}, b{0.05f,1,1,2000};
  assert(corroborates(a,b,7000));
  assert(!corroborates(a,b,9000));
  b.timestamp = 0;
  assert(!corroborates(a,b,7000));
  b.timestamp = UINT32_MAX-6000;
  assert(!corroborates(a,b,7000));
  b.timestamp = 3000;
  b.az = -1;
  assert(!corroborates(a,b,7000));
  b.az = 1; b.ax = 0.3f;
  assert(!corroborates(a,b,7000));
  b.ax = 0; b.gy = 11;
  assert(!corroborates(a,b,7000));
  a.timestamp = b.timestamp = UINT32_MAX-100;
  b.gy = 0;
  assert(corroborates(a,b,5000));
}
