// One tick, public pitch differences and side marks only. No court or device.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace learned96 {
using T=std::array<double,3>;
constexpr int taps=9, features=16, width=3*features;
using Kernel=std::array<double,taps>;
inline double avg(const T& v) {return (v[0]+v[1]+v[2])/3.;}
inline double sat(double x,double limit=2.){return std::clamp(x,-limit,limit);}
inline double limit(double x,double ref,double rate){
    auto room=[](double z){return std::min({8.,z,std::floor((z+4.)*.5)});};
    const double lo=std::max(-room(34.+ref),rate-4.);
    const double hi=std::min( room(34.-ref),rate+4.);
    return std::min(hi,std::max(std::nearbyint(x),lo));
}

struct Lesson {
    Kernel weights{};
    int updates=0;
    double prediction(const Kernel& x,int n=0){
        double y=0.;
        for(int i=n;i<taps;i++)y+=weights[i]*x[i-n];
        return y;
    }
    void update(const Kernel& x,double y){
        double norm=0.;
        for(double u:x)norm+=u*u;
        if(norm<.04)return;
        double change=.39*sat(y-prediction(x),1.6)/(.8+norm);
        for(int i=0;i<taps;i++)weights[i]+=x[i]*change;
        updates++;
    }
};

struct Drive {
    Kernel past{};
    double drift{},last_y{},last_t{},speed{};
    T shift{},slide{};
    bool seen=false;
    T delta(const double* w,Lesson& memory,int mode,double h,double v,double y,
            double stamp,bool fresh,const T& ref,const T& u,const T& q,const T& dq){
        for(int k=taps-1;k>0;k--)past[k]=past[k-1];
        past[0]=(.5*u[0]+.32*u[1]+.18*u[2])/6.;
        if(fresh){
            double dt=stamp-last_t;
            if(seen && dt>=.010 && dt<=.100){
                speed=sat((y-last_y)/(.20*dt));
                if(mode!=2)memory.update(past,speed);
            }else speed=0.;
            seen=true; last_y=y; last_t=stamp;
        }
        double sign=mode==3?-1.:1.;
        double a=sat(sign*memory.prediction(past,2));
        double b=sat(sign*memory.prediction(past,4));
        double z=sat((h-.065)/.10),v0=sat(v/1.4),r=avg(u)/6.;
        double x[]={1.,z,v0,std::abs(v0),z*v0,avg(ref)/20.,r,
                    sat((avg(ref)-avg(q))/14.),sat(avg(dq)/5.),sat(y/.014),
                    speed,a,b,z*b,v0*a,(u[0]-u[2])/10.};
        static_assert(sizeof(x)==features*sizeof(double));
        T ans{};
        for(int i=0;i<3;i++){
            for(int j=0;j<features;j++)ans[i]+=x[j]*w[i*features+j];
            ans[i]=18.*std::tanh(ans[i]/6.);
        }
        return ans;
    }

    // During practice the CL2039 readout is cold each time. Only the new
    // movement-to-lens association can carry between simulated offers.
    T issue(const double* base,const T& change,double gap,double v,double lateral,double dx,
            bool fresh,const T& ref,const T& u,const T& q,const T& dq){
        auto nl=base+36;
        auto steer=base+84;
        const double p[]={sat((gap-.065)/.10,1.8),sat(v/1.4,1.8),sat(avg(u)/6.,1.8),
            sat((avg(ref)-avg(q))/12.,1.8),sat(avg(dq)/5.,1.8)};
        std::array<double,4> unit{};
        for(int i=0;i<4;i++){
            double sum=0.;
            for(int j=0;j<5;j++)sum+=nl[i*5+4+j]*p[j];
            unit[i]=std::tanh(sum);
        }
        if(fresh)drift+=.45*(sat(dx,.38)-drift);
        double strength=1./(1.+std::exp(-sat(.60*steer[18],9.)));
        double x=sat(lateral/.050),b=sat(drift/.130);
        T origin{},relative{},res{};
        for(int i=0;i<3;i++){
            origin[i]=ref[i]-shift[i];
            relative[i]=u[i]-slide[i];
        }
        double z=std::clamp((gap-.065)/.10,-1.,1.5),vv=sat(v/1.4,1.5);
        double error=avg(ref)-avg(q),m=avg(dq)-avg(slide);
        for(int i=0;i<3;i++){
            const double f[]={1.,z,vv,std::abs(vv),std::max(z,0.)*vv,avg(origin)/18.,
                avg(relative)/5.,error/10.,m/5.,(origin[i]-avg(origin))/18.,
                (relative[i]-avg(relative))/5.,(ref[i]-q[i]-error)/10.};
            double r=change[i];
            for(int j=0;j<4;j++)r+=nl[24+4*i+j]*unit[j];
            for(int j=0;j<12;j++)r+=base[i*12+j]*f[j];
            double y=limit(r,origin[i],relative[i]);
            auto s=steer+6*i;
            double want=sat((1.2*b*s[2]+1.4*x*s[3]+1.1*std::abs(x)*s[5])*strength,29.);
            double d=sat(.40*(want-shift[i]),4.);
            res[i]=limit(y+d,ref[i],u[i]);
            slide[i]=std::clamp(res[i]-((y+d)-d),std::min(d,0.),std::max(d,0.));
            shift[i]+=slide[i];
        }
        return res;
    }
};
}
