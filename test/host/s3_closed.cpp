#include "../../src/s3_actor.h"

static s3actor::Controller controller;

extern "C" __declspec(dllexport) int ride_step(int reset, const float* raw, const int* ch,
                                              float* action, float* observation) {
  if (reset) controller.reset();
  s3actor::Sample s{};
  s.pitch=raw[0]; s.pitchRate=raw[1]; s.roll=raw[2]; s.rollRate=raw[3]; s.yawRate=raw[4];
  s.right=raw[5]; s.left=raw[6]; s.heightLeft=raw[7]; s.heightRight=raw[8];
  s.travel=raw[9];
#ifdef S3_HEADING_PROFILE
  s.trimRad=raw[10]; s.dt=.005f;
#endif
  s3actor::Output out;
  if (!s3actor::targets(ch,s) || !controller.step(s,out)) return 0;
  memcpy(action,controller.last,sizeof(controller.last));
  memcpy(observation,controller.x,sizeof(controller.x));
  return 1;
}
