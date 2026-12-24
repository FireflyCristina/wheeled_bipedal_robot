#pragma once

#include <stdint.h>
#include "s3_weights.h"  // Motion profile follows the exported actor.

namespace v8 {

struct WheelPins {
  int in1, in2, in3, enable, fault;
};

constexpr WheelPins wheels[] = {{6, 5, 4, 7, 15}, {13, 12, 9, 18, 8}};
constexpr int i2cA_Sda = 10, i2cA_Scl = 11;
constexpr int i2cB_Sda = 16, i2cB_Scl = 17;
constexpr int sbusRx = 35;
constexpr int pcaOe = 21;
constexpr uint8_t imu1 = 0x68, imu2 = 0x68, imu3 = 0x69;
constexpr uint8_t encoder = 0x36, pca = 0x40;
constexpr uint32_t i2cHz = 400000;
constexpr uint32_t focPeriodUs = 500;
constexpr uint32_t balancePeriodUs = 4000;
constexpr uint32_t auxiliaryPeriodUs = 10000;
constexpr uint32_t legPeriodUs = 20000;

constexpr unsigned polePairs = 7;
constexpr float motorSupplyVolts = 12.0f;
constexpr float alignVolts = 0.6f;
constexpr float maxWheelVolts = 3.0f;
constexpr float maxAlignVolts = 4.0f; // Only for the timed, unloaded sweep.
static_assert(maxAlignVolts <= motorSupplyVolts / 2, "Sine PWM modulation limit");
// Encoder order: bus A right, bus B left. Driver mapping is in main.cpp.
constexpr int rawForwardSign[] = {1, -1};
constexpr int pitchSign = 1;
constexpr float pitchTrimDeg = 0;
constexpr float pitchP = 0.39f;  // V/deg, initial model estimate
constexpr float pitchD = 0.035f; // V/(deg/s)
constexpr float speedP = 0.45f;  // deg/(rad/s)
constexpr float speedI = 0.075f; // deg/rad
constexpr float speedFeed = 0.09f; // V/(rad/s), target only
constexpr float turnVolts = 0.3f;

constexpr float legMinMm = 85;
constexpr float legHomeMm = 100;
constexpr float legMaxMm = 135;
static_assert(legMinMm < legHomeMm && legHomeMm < legMaxMm, "Invalid leg home height");
constexpr float legAngleMinDeg = 15;
constexpr float legAngleMaxDeg = 75;
constexpr float legSpeedMmS = 50;
constexpr float legAccelMmS2 = 200;
#ifdef S3_HEADING_PROFILE
constexpr float legRollMaxDeg = 12;
constexpr float legHalfTrackMm = 82.5f;
#else
constexpr float legRollMaxDeg = 10;
// Effective lateral spacing for differential extension, pending measurement.
constexpr float legHalfTrackMm = 50;
#endif

// Each angle is measured down from the outward horizontal on that crank.
// Each endpoint pairs a calibrated linkage angle (degrees) with its measured
// servo input pulse (microseconds). Logical order: LF, LR, RF, RR.
// Robot perspective, PCA9685 CH0..CH3: LF, LR, RR, RF.
constexpr uint8_t legIndexByChannel[4] = {0, 1, 3, 2};
// Measured sign of outward-down angle change with increasing pulse, LF/LR/RF/RR.
constexpr int8_t angleSignByLeg[4] = {1, -1, -1, 1};
// Raw horizontal references in PCA channel order (LF, LR, RR, RF).
// CH3 estimated from 395 at +2 deg and 400 at +1 deg, not measured at zero.
constexpr uint16_t horizontalTicksByChannel[4] = {257, 353, 240, 403};
// LF, LR, RF, RR. Positive trim commands more downward rotation.
constexpr float defaultLegTrimDeg[4] = {0, 0, 0, 0};
constexpr float maxLegTrimDeg = 5.0f;
struct ServoRange {
  float angleAtMinPulse, angleAtMaxPulse;
  uint16_t minPulseUs, maxPulseUs;
};
// Keep the calibrated counts invariant across the nominal 20 ms conversion.
constexpr uint16_t pulseUs(uint16_t ticks) {
  return (uint32_t(ticks) * 20000 + 2048) / 4096;
}
constexpr uint16_t pulseTicks(uint16_t us) {
  return (uint32_t(us) * 4096 + 10000) / 20000;
}
// Physical angle endpoints already include spline indexing. Do not add the
// previous estimated mounting offsets to these per-servo calibrations.
constexpr ServoRange servoRanges[] = {
    {0, 71, pulseUs(horizontalTicksByChannel[0]), pulseUs(430)},
    {64.5f, 0, pulseUs(185), pulseUs(horizontalTicksByChannel[1])}, // observed 64-65 deg
    {82.5f, 0, pulseUs(190), pulseUs(horizontalTicksByChannel[3])},
    {0, 75, pulseUs(horizontalTicksByChannel[2]), pulseUs(430)},
};

} // namespace v8
