#pragma once
#include <stdint.h>
#include <math.h>

// A backup can justify holding one cycle only. Never manufacture a timestamp.
template <class Sample>
bool corroborates(const Sample& last, const Sample& backup, uint32_t now) {
  if (!last.timestamp || !backup.timestamp || now - last.timestamp >= 8000 ||
      now - backup.timestamp >= 12000) return false;
  const float a = last.ax*last.ax + last.az*last.az;
  const float b = backup.ax*backup.ax + backup.az*backup.az;
  const float dot = last.ax*backup.ax + last.az*backup.az;
  // Projected gravity within about 8 degrees, comparable pitch rate.
  return a > 0.64f && a < 1.44f && b > 0.64f && b < 1.44f &&
         dot > 0 && dot*dot > 0.981f*a*b && fabsf(last.gy - backup.gy) < 10.f;
}
