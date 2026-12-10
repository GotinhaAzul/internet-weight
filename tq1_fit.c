#include <stdint.h>
#include <math.h>
#include <string.h>
static uint8_t encode(unsigned x) { return (uint8_t)((x*256+242)/243); }

void iw_tq1_fit(const float *x, void *dst, int64_t n) {
    uint8_t *out=dst;
    for (int64_t p=0;p<n/256;p++,x+=256,out+=54) {
        float cap=0,absx[256],sums[32]={0};
        unsigned counts[32]={0},idx[256],q[256];
        for(int i=0;i<256;i++){absx[i]=fabsf(x[i]);if(absx[i]>cap)cap=absx[i];}
        if(!cap){memset(out,0,54);continue;}
        const float mul=31.999f/cap;
        for(int i=0;i<256;i++){
            unsigned v=(unsigned)(absx[i]*mul);if(v>31)v=31;
            idx[i]=v;sums[v]+=absx[i];counts[v]++;
        }
        unsigned best=0,count=0;
        float sum=0,score=-1,scale=0;
        for(int v=31;v>=0;v--){
            sum+=sums[v];count+=counts[v];
            if(sums[v] && sum*sum/count>score){score=sum*sum/count;best=(unsigned)v;scale=sum/count;}
        }
        sum=0;count=0;
        for(int i=0;i<256;i++)if(absx[i]>=cap*.5f){sum+=absx[i];count++;}
        int stock=count && sum*sum/count>score;
        if(stock)scale=sum/count;
        for(int i=0;i<256;i++)
            q[i]=(stock?absx[i]>=cap*.5f:idx[i]>=best)?(x[i]<0?0:2):1;
        for(int i=0;i<32;i++){unsigned t=0;for(int j=0;j<5;j++)t=t*3+q[i+j*32];out[i]=encode(t);}
        for(int i=0;i<16;i++){unsigned t=0;for(int j=0;j<5;j++)t=t*3+q[160+i+j*16];out[32+i]=encode(t);}
        for(int i=0;i<4;i++){unsigned t=0;for(int j=0;j<4;j++)t=t*3+q[240+i+j*4];out[48+i]=encode(t*3);}
        _Float16 d=(_Float16)scale;memcpy(out+52,&d,2);
    }
}

static int level(float w,float inv) {
    float v=w*inv;int q=(int)(v+(v<0?-.5f:.5f));return q < -1 ? -1 : q > 2 ? 2 : q;
}

void iw_q20_fit(const float *x,void *dst,int64_t n) {
    uint8_t *out=dst;
    const float ratios[]={.22f,.4f,.62f,1.0f};
    for(int64_t p=0;p<n/64;p++,x+=64,out+=18){
        float cap=0,best=0,minerr=INFINITY;
        for(int i=0;i<64;i++)if(fabsf(x[i])>cap)cap=fabsf(x[i]);
        if(!cap){memset(out,0,18);continue;}
        for(int sign=1;sign>=-1;sign-=2)for(int t=0;t<4;t++){
            float d=cap*ratios[t]*sign;
            for(int it=0;it<2;it++){
                float num=0,den=0,inv=1/d;
                for(int i=0;i<64;i++){int q=level(x[i],inv);num+=x[i]*q;den+=(float)(q*q);}
                if(den&&num)d=num/den;
            }
            float err=0,inv=1/d;
            for(int i=0;i<64;i++){float e=x[i]-d*level(x[i],inv);err+=e*e;}
            if(err<minerr){minerr=err;best=d;}
        }
        _Float16 d=(_Float16)best;memcpy(out,&d,2);
        for(int j=0;j<16;j++){
            unsigned q=0;
            for(int k=0;k<4;k++)q|=(unsigned)(level(x[j*4+k],1/best)+1)<<(2*k);
            out[j+2]=(uint8_t)q;
        }
    }
}
