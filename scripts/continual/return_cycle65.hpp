// CL2065. A sensory controller, without simulator or device interfaces.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace cycle65 {
using Triple=std::array<double,3>;
constexpr int basis=11, horizon=4, hidden=2, drive=8, features=18;
constexpr int width=2+hidden*drive+features*3;
constexpr int memory=2*basis;
using Input=std::array<double,basis>;
using Pair=std::array<double,2>;

inline double mean(Triple v){return (v[0]+v[1]+v[2])/3.;}
inline double clip(double x){return std::clamp(x,-2.,2.);}
inline double stop(double room){return std::min({8.,room,std::floor(.5*(room+4.))});}

// The same map both predicts and learns from the later received observation.
// No updates using absent observations. Separate short-lived buffers below.
struct Prediction {
    double weights[2][basis]{};
    Pair forecast(const Input& x)const{
        Pair out{};
        for(int i=0;i<2;i++)for(int k=0;k<basis;k++)out[i]+=weights[i][k]*x[k];
        return out;
    }
    void learn(const Input& x,const Pair& actual){
        double scale=2.;
        for(double v:x)scale+=v*v;
        auto pred=forecast(x);
        for(int i=0;i<2;i++){
            double eta=.32*clip(actual[i]-pred[i])/scale;
            for(int k=0;k<basis;k++)weights[i][k]+=eta*x[k];
        }
    }
};
static_assert(sizeof(Prediction)==sizeof(double)*memory);

struct Actor {
    Input buffer[horizon]{};
    bool valid[horizon]{};
    Pair state{};
    double old_speed{}, drift{};
    bool live=false;
    int cursor{};
    Triple read(const double* w,Prediction& lesson,const Triple& ref,const Triple& rate,
                const Triple& q,const Triple& dq,double h,double v,double offset,
                double horizontal,bool fresh,int mode){
        double z=clip((h-.073)/.085),speed=clip(v/1.30);
        double change=live && fresh?clip(speed-old_speed):0.;
        live=true;
        old_speed=speed;
        if(fresh)drift+=.46*(std::clamp(horizontal,-.40,.40)-drift);
        double u=mean(ref),r=mean(rate),error=u-mean(q),movement=mean(dq);
        Input x={1.,z,speed,std::abs(speed),clip(z*speed),change,clip(u/14.),
                 clip(r/5.),clip(error/11.),clip(movement/4.),clip((rate[0]-rate[2])/9.)};
        if(fresh && valid[cursor] && mode!=2)lesson.learn(buffer[cursor],{z,speed});
        valid[cursor]=fresh;
        buffer[cursor]=x;
        cursor=(cursor+1)%horizon;
        auto pred=lesson.forecast(x);
        double a=clip(pred[0]),b=clip(pred[1]);
        double theta=.765+.32*std::tanh(w[0]);
        double amplitude=1.30+.50*std::tanh(w[1]);
        double c=std::cos(theta)*amplitude,s=std::sin(theta)*amplitude;
        double p[]={1.,z,speed,change,r/5.,movement/4.,a,b};
        Pair next{};
        for(int j=0;j<2;j++){
            double drive_value=0.;
            for(int k=0;k<drive;k++)drive_value+=w[2+j*drive+k]*p[k];
            double old=c*state[j]+(j==1?s:-s)*state[1-j];
            next[j]=std::tanh((mode==3?0.:old)+.37*drive_value);
        }
        state=next;
        Triple result{};
        for(int j=0;j<3;j++){
            const double* row=w+2+hidden*drive+j*features;
            double input[]={1.,z,speed,std::abs(speed),change,x[7],x[6],x[8],x[9],
                            clip((ref[j]-u)/15.),clip((rate[j]-r)/6.),
                            state[0],state[1],a,b,clip(offset/.046),clip(drift/.16),x[4]};
            static_assert(sizeof(input)==features*sizeof(double));
            double z=0.;
            for(int k=0;k<features;k++)z+=row[k]*input[k];
            double command=std::nearbyint(3.7*z);
            double lo=std::max(-stop(34.+ref[j]),rate[j]-4.);
            double hi=std::min( stop(34.-ref[j]),rate[j]+4.);
            result[j]=std::clamp(command,lo,hi);
        }
        return result;
    }
};
} // namespace cycle65
