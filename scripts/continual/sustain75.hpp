// CL2075. Direct sensory feedback. No simulator or device imports.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace sustain75 {
using Axis = std::array<double,3>;
constexpr double tau=6.283185307179586;
constexpr double prior=.260;
constexpr int terms=18, width=3*terms+4;
double limit(double x){return std::clamp(x,-1.6,1.6);}
double brake(double room){return std::min({8.,room,std::floor((room+4.)*.5)});}
double avg(Axis u){return (u[0]+u[1]+u[2])/3.;}

struct Memory {
    double period=prior;
    int count{};
    void learn(double interval){
        if(interval>=.17 && interval<=.42){
            double step=count?.23:.55;
            period+=step*(std::clamp(interval,.195,.35)-period);
            ++count;
        }
    }
};

struct Phase {
    double last=-1., min_time=-1., old_v{}, phase{}, seen{}, drift{}, turn{}, strength{};
    Axis read(const double* w, Memory& memory, int mode, const Axis& ref, const Axis& rate,
              const Axis& q,const Axis& dq,double now,double h,double v,double offset,
              double horizontal,double stamp,double dt,bool fresh){
        // Time stamp is a delivery mark. Approximate image age is shared, never installed per lens.
        bool first=last<0.;
        bool minimum=fresh && !first && old_v<=0. && v>0. && h<.098;
        double low=stamp-.5*dt;
        if(minimum){
            low-=dt*v/(v-old_v);
            if(min_time>=0. && mode!=2)memory.learn(low-min_time);
            min_time=low;
        }
        double m=(memory.period-prior)*(mode==3?-1.:1.);
        double T=std::clamp(prior+.04*std::tanh(w[0])+m*(.8+.6*std::tanh(w[1])),.184,.362);
        double omega=tau/T;
        if(!first)phase+=omega*(now-last);
        if(fresh || first){
            old_v=v;
            drift+=.40*(std::clamp(horizontal,-.4,.4)-drift);
            double z=std::max(0.,h-.020);
            double speed=std::clamp(v-.5*9.81*dt,-2.4,2.4);
            double magnitude=std::sqrt(speed*speed+19.62*z);
            double lag=now-stamp+.040;
            double age=(magnitude-speed)/9.81;
            double left=(magnitude+speed)/9.81;
            double onset=now-low+.040;
            // A circular innovation weights the nearer end of the visible arc.
            double observed=omega*(lag+(speed>0.?age:-left));
            if(minimum)observed=omega*onset;
            double gain=.49+.32*std::tanh(w[2]);
            if(first)phase=observed;
            else phase+=gain*std::remainder(observed-phase,tau);
            seen=now;
            strength=limit((magnitude-1.16)/.63);
        }
        last=now;
        double u=avg(ref), e=u-avg(q), r=avg(rate), a=avg(dq);
        double s=std::sin(phase), c=std::cos(phase);
        double persistence=std::exp(-std::max(0.,now-seen-.035)*14.);
        double b=limit(m/.050);
        double side=limit(offset/.05), dx=limit(drift/.18);
        double corr=side+std::tanh(w[3])*dx;
        Axis out{};
        for(int k=0;k<3;k++){
            double x[]={1.,s,c,limit(v/1.4),limit((h-.073)/.08),strength,
                        b,b*s,b*c,limit(u/22.),limit((ref[k]-u)/18.),limit(e/13.),
                        limit(r/6.),limit((rate[k]-r)/5.),limit(a/4.),limit(dq[k]/5.),
                        limit(corr),dx};
            static_assert(sizeof(x)==terms*sizeof(double));
            double response=0.;
            for(int l=0;l<terms;l++)response+=x[l]*w[4+k*terms+l];
            double intended=std::nearbyint(5.*response*persistence);
            double lo=std::max(-brake(34.+ref[k]),rate[k]-4.);
            double hi=std::min(brake(34.-ref[k]),rate[k]+4.);
            out[k]=std::clamp(intended,lo,hi);
        }
        return out;
    }
};
}
