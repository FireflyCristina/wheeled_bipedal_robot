#include "turn_boost.h"
extern "C" float boost(float peak,float yaw,float height,float lean,float left,float right) {
  return ride::turnBoost(peak,yaw,height,lean,left,right);
}
