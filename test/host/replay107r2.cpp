#include <cstdio>
#include "assist_107r2.h"
#include <io.h>
#include <fcntl.h>
using namespace p104;
int main(){
  _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
  DampingR2 alg[4];
  Control net; Sample s{}; Target t{0,0,.09f,0};
  float x[5]; uint32_t now=0;
  while(fread(x,sizeof(x),1,stdin)==1){
    now+=uint32_t(x[0]);s.p=x[1];s.gy=x[2];
    float result[4][4];
    for(int i=0;i<4;i++){
      net.old[0]=x[3];net.old[1]=x[4];
      DampingR2 before=alg[i];
      for(int j=0;j<3;j++){
        net.old[0]=x[3]+(j==1?.15f:0);
        DampingR2 copy=before;
        copy.apply(net,s,t,j==2?.5f:0,now,true,ModeR2(i));
        result[i][j]=net.old[0];
        if(!j)alg[i]=copy;
      }
      result[i][3]=alg[i].strength;
    }
    if(fwrite(result,sizeof(result),1,stdout)!=1)return 1;
  }
  return 0;
}
