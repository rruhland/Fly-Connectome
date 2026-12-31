// CL2065 offline practice. The player in the header never sees the court.
#include "return_cycle65.hpp"
#include "paddle_mirror.cpp"
#include <cstring>

namespace practice65 {
using namespace cycle65;
constexpr int steps=50, outputs=15, noise_dim=6;

struct Body {
    bool recovery[3]{};
    double ring[3][11]{};
    Triple next(const double* kernel,const Triple& delta){
        Triple out{};
        for(int j=0;j<3;j++){
            recovery[j]|=delta[j]<0.;
            const int role=delta[j]<=0.?0:recovery[j]?1:2;
            const double* step=kernel+(role*3+j)*11;
            for(int k=0;k<11;k++){
                ring[j][k]=ring[j][std::min(10,k+1)]+delta[j]*step[k];
            }
            out[j]=ring[j][0];
        }
        return out;
    }
};

struct Point {double y,x,u;};

Point camera(const double* s){
    // Approximate CL1954 stationary projection, no observation of physical contact.
    double z=s[14]-.152, a=.49-s[12], b=1./std::max(.05,a-.079*z);
    double zz=s[8]+.006*s[11]-.152, aa=.49-s[6], bb=1./std::max(.05,aa-.079*zz);
    double h=565.*((z+.079*a)*b-(zz+.079*aa)*bb);
    double l=565.*(s[13]+.043)*b;
    return {h,l-565.*(s[7]+.043)*bb,l};
}

struct View{
    bool active=false,locked=false,expired=false;
    int last=-100;
    double stamp=0.,u=0.,h=0.,v=0.,x=0.,dx=0.;
    bool expose(int j,const double* noise,const Point* history){
        int middle=static_cast<int>(noise[0]);
        bool fresh=false;
        if(middle>0 && middle+8<=j*20){
            double y=0,u1=0,l=0;
            for(int k:{-8,-4,0,4,8}){
                auto& f=history[j*20-middle+k];
                y+=f.y; u1+=f.u; l+=f.x;
            }
            double depth=std::nearbyint(.20*y+noise[2])*noise[4];
            double right=std::nearbyint(.20*u1+noise[3])*noise[4];
            double gap=std::nearbyint(.20*l+noise[3])*noise[4];
            double dt=noise[1]-stamp;
            if(depth>-.005 && depth<.31 && std::abs(gap)<.19){
                if(dt>.0099 && dt<.1001 && last>=0){
                    v=(depth-h)/dt;
                    dx=(right-u)/dt;
                    fresh=true;
                    // Vary the stationary optical evidence required during practice.
                    if(!expired && !locked && v<-.45 && depth<noise[5] && dt<.071){
                        active=locked=true;
                    }
                }
                last=j;
                h=depth; u=right; x=gap; stamp=noise[1];
            }
        }
        if(active && j-last>4){active=false; expired=true;}
        return fresh;
    }
};

struct Grade {
    double clearance[steps]{}, speed[steps]{}, radius[steps]{}, z{};
    double center[steps]{}, energy{},rough{};
    int ordinal=0;
    void observe(const double* sample){
        if(sample[19]==0.)return;
        if(sample[23]>0.){
            ++ordinal; z=sample[14];
            speed[ordinal]=sample[21]; radius[ordinal]=sample[22];
        }
        if(!ordinal)return;
        double gap=-.026;
        for(int j=0;j<3;j++)gap+=(sample[12+j]-sample[6+j])*sample[9+j];
        double rise=std::min(gap,sample[14]-z);
        if(rise>clearance[ordinal]){
            clearance[ordinal]=rise;
            center[ordinal]=std::hypot(sample[12]-sample[6],sample[13]-sample[7]);
        }
    }

    void report(double* out,int start,int end){
        double quality=0., support=1.;
        int series[3]{};
        double tests[]={.025,.045,.050};
        for(int j=2;j<=ordinal;j++){
            double h=clearance[j],v=speed[j];
            for(int k=0;k<3;k++)if(j==series[k]+2 && h>=tests[k] && v>.05)series[k]++;
            double a=std::clamp((h-.008)/.053,0.,1.);
            double b=std::clamp((v+.015)/.17,0.,1.);
            double centered=std::exp(-std::pow(radius[j]/.061,2)-std::pow(center[j]/.09,2));
            double formed=(.20*a+.24*b+.56*a*b)*(.56+.44*centered);
            quality+=support*formed;
            support*=.25+.75*std::min(1.,a*b*1.4);
        }
        double effort=.000043*energy+.000090*rough;
        double bonus=series[1]+.55*series[2]+.26*series[0]+.9*(series[1]>=2)
                    +.85*(series[1]>=3)+.45*(series[1]>=4);
        double cost=1.35*quality+bonus-effort;
        double ans[]={cost,double(series[1]),double(series[0]),double(series[2]),quality,effort,
                      double(ordinal),speed[2],clearance[2],speed[3],clearance[3],speed[4],
                      clearance[4],double(start),double(end)};
        std::copy(ans,ans+outputs,out);
    }
};

void run(const double* w,const double* p,const double* kernel,const double* noise,
         Prediction& saved,int mode,double* out,double* trace){
    Actor brain{};
    Prediction learning=mode==1 || mode==2?Prediction{}:saved;
    Court court{};
    court.reset(p);
    double initial[26]{};
    court.observe(initial);
    Point view[steps*20+1]{};
    view[0]=camera(initial);
    Body body{};
    Grade grade{};
    View eye{};
    Triple ref{},rate{},q{},dq{},dd{};
    int start=steps, end=steps;
    for(int j=0;j<steps;j++){
        bool fresh=eye.expose(j,noise+j*noise_dim,view);
        Triple u{};
        if(eye.active){
            if(start==steps)start=j;
            u=brain.read(w,learning,ref,rate,q,dq,eye.h,eye.v,eye.x,eye.dx,fresh,mode);
        }
        if(eye.expired && end==steps)end=j;
        double* rec=trace?trace+j*23:nullptr;
        if(rec){
            double head[]={double(eye.active),double(fresh),eye.h,eye.v,eye.x,eye.dx,
                           q[0],q[1],q[2],dq[0],dq[1],dq[2],
                           ref[0],ref[1],ref[2],rate[0],rate[1],rate[2],brain.state[0],brain.state[1],u[0],u[1],u[2]};
            std::copy(head,head+23,rec);
        }
        for(int k=0;k<3;k++){
            ref[k]+=u[k];
            double d=u[k]-rate[k];
            grade.rough+=(d-dd[k])*(d-dd[k]);
            grade.energy+=u[k]*u[k];
            dd[k]=d;
        }
        rate=u;
        Triple measured=body.next(kernel,u);
        double frame[22*26];
        observed(&court,measured.data(),1,1,frame);
        int index=j*20;
        for(int t=0;t<22;t++){
            const double* sensor=frame+26*t;
            if(t!=4 && t!=20)view[++index]=camera(sensor);
            if(!eye.expired)grade.observe(sensor);
        }
        for(int k=0;k<3;k++){
            double v=std::nearbyint(frame[21*26+2+k]);
            dq[k]=v-q[k];
            q[k]=v;
        }
        if(!trace && j>=end+1)break;
    }
    grade.report(out,start,end);
    if(mode!=1 && mode!=2)saved=learning;
}

// The per-lane state belongs to prior offers in the same lane only.
} // namespace practice65

extern "C" void cycle65_trials(const double* weights,int nw,const double* params,
                               const double* kernels,const double* evidence,
                               int groups,int offers,int mode,double* out,double* trace,double* memory_out){
    using namespace practice65;
    for(int a=0;a<nw;a++)for(int i=0;i<groups;i++){
        Prediction learned{};
        for(int j=0;j<offers;j++){
            int case_idx=i*offers+j;
            int k=a*groups*offers+case_idx;
            run(weights+width*a,params+case_idx*192,kernels+99*i,
                evidence+steps*noise_dim*case_idx,learned,mode,out+outputs*k,
                trace?trace+steps*23*k:nullptr);
            if(memory_out)std::memcpy(memory_out+memory*k,&learned,sizeof(learned));
        }
    }
}
