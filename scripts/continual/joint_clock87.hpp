// CL2087. Mechanical state, entirely internal to the offline simulation.
// Evaluated at every field physics boundary. No extra wave or additive delay.
#pragma once
#include "wrist_clock79.hpp"
#include "blade_clock84.hpp"
#include <cstring>

namespace motion87 {
using Vec=wrist79::Pitch;
struct Motor {
    wrist79::Clock clock{};
    wrist79::Body model{};
    blade84::Clock blade{};
    Vec prior{},requested{},last{},end{};
    double ring[3][11]{};
    bool decreasing[3]{};
    bool clocked{};
    int kind=-1;
    double receipt=.007602;
    double kernels[99]{};

    void setup(const double* law,const double* k,double ack,int profile){
        if(!(ack>=0 && ack<=1./30) || profile < -1 || profile >= 6)
            throw std::invalid_argument("bad timing or attachment");
        if(law){
            std::memcpy(&model,law,sizeof(model));
            if(!model.valid())throw std::invalid_argument("invalid arm");
            clocked=true;
        }else std::memcpy(kernels,k,sizeof(kernels));
        receipt=ack;
        kind=profile;
    }

    void begin(const double* u){
        prior=requested;
        last=end;
        for(int j=0;j<3;j++){
            if(!(std::abs(u[j])<=512.))throw std::invalid_argument("bad reference");
            requested[j]=u[j];
            if(clocked)continue;
            double delta=requested[j]-prior[j];
            decreasing[j]|=delta<0.;
            int sign=delta<=0.?0:decreasing[j]?1:2;
            const double* curve=kernels+11*(sign*3+j);
            for(int k=0;k<11;k++)
                ring[j][k]=ring[j][std::min(k+1,10)]+delta*curve[k];
            end[j]=ring[j][0];
        }
    }

    Vec position(double left,double right){
        if(clocked){
            if(left<receipt)end=clock.step(model,prior,std::min(right,receipt)-left);
            if(right>receipt)end=clock.step(model,requested,right-std::max(left,receipt));
            return end;
        }
        Vec out{};
        for(int j=0;j<3;j++)out[j]=last[j]+(end[j]-last[j])*(right*30.);
        return out;
    }
};
}
