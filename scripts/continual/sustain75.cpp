// CL2075. Offline population training only. Uses the unchanged CL2065 court.
#include "sustain75.hpp"
#include "return_cycle65.cpp"

namespace sustain75 {
using practice65::steps;
using practice65::outputs;
using practice65::noise_dim;
constexpr int stride=27;

void run(const double* w,const double* p,const double* kernel,const double* noise,
         Memory& memory,int mode,double* out,double* trace){
    Phase actor;
    Court court{};
    court.reset(p);
    double initial[26]{};
    court.observe(initial);
    practice65::Point view[steps*20+1]{};
    view[0]=practice65::camera(initial);
    practice65::Body body{};
    practice65::Grade grade{};
    practice65::View eye{};
    Axis ref{},rate{},q{},dq{},dd{};
    int start=steps, end=steps;
    double dt=1./30., linger=0.;
    for(int j=0;j<steps;j++){
        double previous=eye.stamp;
        bool fresh=eye.expose(j,noise+j*noise_dim,view);
        if(fresh)dt=eye.stamp-previous;
        Axis u{};
        if(eye.active){
            if(start==steps)start=j;
            u=actor.read(w,memory,mode,ref,rate,q,dq,j/30.,eye.h,eye.v,eye.x,eye.dx,eye.stamp,dt,fresh);
        }
        if(eye.expired && end==steps)end=j;
        if(trace){
            double head[]={double(eye.active),double(fresh),eye.h,eye.v,eye.x,eye.dx,
                           q[0],q[1],q[2],dq[0],dq[1],dq[2],
                           ref[0],ref[1],ref[2],rate[0],rate[1],rate[2],
                           eye.stamp,dt,u[0],u[1],u[2],memory.period,
                           double(memory.count),actor.phase,actor.min_time};
            static_assert(sizeof(head)==stride*sizeof(double));
            std::copy(head,head+stride,trace+j*stride);
        }
        for(int k=0;k<3;k++){
            ref[k]+=u[k];
            double d=u[k]-rate[k];
            grade.rough+=(d-dd[k])*(d-dd[k]);
            grade.energy+=u[k]*u[k];
            dd[k]=d;
        }
        rate=u;
        Axis measured=body.next(kernel,u);
        double frame[22*26];
        observed(&court,measured.data(),1,1,frame);
        int index=j*20;
        for(int t=0;t<22;t++){
            const double* sensor=frame+26*t;
            if(t!=4 && t!=20)view[++index]=practice65::camera(sensor);
            if(!eye.expired)grade.observe(sensor);
        }
        for(int k=0;k<3;k++){
            double v=std::nearbyint(frame[21*26+2+k]);
            dq[k]=v-q[k];
            if(eye.expired)linger+=std::abs(dq[k]);
            q[k]=v;
        }
        if(!trace && j>=end+10)break;
    }
    grade.report(out,start,end);
    // Extra credit for staying aloft and about to lift again. No episode label goes into the actor.
    double credit=0.;
    for(int j=2;j<=grade.ordinal;j++){
        double rise=grade.clearance[j], speed=grade.speed[j];
        double load=std::clamp((speed+.03)/.26,0.,1.);
        double height=std::clamp((rise-.01)/.065,0.,1.);
        credit+=load*height;
        if(speed<=.05 || rise<.045)break;
    }
    out[0]+=.9*credit+1.2*std::max(0.,out[1]-1.)+.55*(out[1]>=4)-.005*linger;
}
}

extern "C" void sustain_trials(const double* weights,int nw,const double* params,
                               const double* kernels,const double* evidence,
                               int groups,int offers,int mode,double* out,double* trace){
    using namespace sustain75;
    for(int a=0;a<nw;a++)for(int i=0;i<groups;i++){
        Memory memory;
        for(int j=0;j<offers;j++){
            if(mode==1)memory=Memory{};
            int idx=i*offers+j;
            int k=a*groups*offers+idx;
            run(weights+width*a,params+idx*192,kernels+99*i,
                evidence+steps*noise_dim*idx,memory,mode,out+outputs*k,
                trace?trace+steps*stride*k:nullptr);
        }
    }
}
