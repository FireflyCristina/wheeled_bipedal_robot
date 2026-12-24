#include "../../src/drive_roll.h"
#include <cassert>
extern "C" __declspec(dllexport) float output(float roll,float v,float yaw,float lean,float h=.100f){
    return driveRoll(roll,v,yaw,lean,h);
}
int main(){
    assert(output(0,.5f,0,0)==-2.75f);
    assert(output(0,-.5f,0,0)==2.25f);
    assert(output(1,0,0,0)==1);
    assert(output(.8f,.5f,.01f,0)==.8f);
    assert(output(-1,-.5f,0,.01f)==-1);
    assert(output(-11,.5f,0,0)==-12);
    assert(output(11,-.5f,0,0)==12);
    assert(output(0,-.5f,0,0,.12f)==0);
    assert(fabsf(output(0,.5f,0,0,.110f)+3.875f)<.0001f);
    assert(fabsf(output(0,.5f,0,0,.120f)+5.f)<.0001f);
    assert(output(0,.5f,0,0,.135f)==-5.f);
    assert(output(0,.35f,0,0,.135f)==-3.5f);
    assert(output(2,.5f,.1f,0,.135f)==2);
    assert(output(2,.5f,0,.1f,.135f)==2);
    assert(fabsf(output(0,-.5f,0,0,.1125f)-1.125f)<.0001f);
}
