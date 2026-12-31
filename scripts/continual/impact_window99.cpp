// Offline objective evaluator using exact field and earlier comparative scoring.
#include <array>
#include <vector>

namespace offline99 {
using Triple=std::array<double,3>;
constexpr int rows=60, cols=20;

struct Grade {
    int hits=0;
    double peaks[61]{},speed[61]{},offset[61]{},time[61]{},drift[61]{};
    double peak_z{};
    void observe(const double* r){
        if(!r[19])return;
        if(r[23]>0.){
            ++hits;
            speed[hits]=r[21]; time[hits]=r[0]; offset[hits]=r[22];
            drift[hits]=std::hypot(r[15],r[16]);
            peak_z=r[14];
        }
        if(!hits)return;
        double gap=-.026;
        for(int i=0;i<3;i++)gap+=(r[12+i]-r[6+i])*r[9+i];
        peaks[hits]=std::max(peaks[hits],std::min(gap,r[14]-peak_z));
    }
    void report(double* out,double variation,double travel){
        int counts[3]{};
        double quality=0., discount=1.;
        for(int j=2;j<=hits && j<10;j++){
            for(int k=0;k<3;k++)if(j==2+counts[k] && speed[j]>.05 &&
                       peaks[j]>=(k==0?.045:k==1?.050:.025))counts[k]++;
            const double h=std::clamp((peaks[j]-.005)/.054,0.,1.);
            const double power=std::clamp((speed[j]+.05)/.238,0.,1.);
            const double align=std::clamp(1.-std::pow(offset[j]/.076,2),0.,1.);
            const double align_next=std::exp(-std::pow(drift[j]/.18,2));
            const double merit=.27*h+.20*power+.53*h*power;
            quality+=discount*(merit*(.7+.13*align+.17*align_next)+.06*align);
            discount*=std::min(1.,.28+1.14*merit);
        }
        double penalty=.000018*travel+.000015*variation;
        double value=1.6*quality+counts[0]+.22*counts[1]+.28*counts[2]
                     +.7*(counts[0]>=2)+.7*(counts[0]>=3)-penalty;
        double x[]={value,double(counts[0]),double(counts[1]),double(counts[2]),
              double(hits),speed[2],peaks[2],offset[2],time[2],speed[3],peaks[3],
              offset[3],time[3],speed[4],peaks[4],time[4],drift[1],drift[2],travel,variation};
        static_assert(sizeof(x)==cols*sizeof(double));
        std::copy(x,x+cols,out);
    }
};

void evaluate(const Rig87& start,const double* force,int steps,double slew,double* out,double* log){
    Rig87 state=start;
    Grade reward{};
    Triple u{},rate{},acc{};
    double travel=0.,variation=0.,buf[22*26];
    auto room=[slew](double r){return std::min({8.,r,std::floor((r+slew)*.5)});};
    for(int t=0;t<steps;t++){
        for(int i=0;i<3;i++){
            double r=std::nearbyint(force[3*t+i]);
            double v=std::clamp(r,std::max(-room(34.+u[i]),rate[i]-slew),
                                std::min( room(34.-u[i]),rate[i]+slew));
            double a=v-rate[i];
            variation+=(a-acc[i])*(a-acc[i]);
            travel+=v*v;
            rate[i]=v; u[i]+=v; acc[i]=a;
            if(log)log[3*t+i]=u[i];
        }
        state.court.step(u.data(),buf,true,state.motor,false);
        for(int j=0;j<22;j++)reward.observe(buf+26*j);
    }
    reward.report(out,variation,travel);
}
}

extern "C" int teacher99(const void* before,const double* raw,int n,int steps,double slew,
                          double* out,double* log){
    using namespace offline99;
    try{
        const Rig87& state=*static_cast<const Rig87*>(before);
        if(state.court.ordinal || steps<1 || steps>60 || (slew!=4 && slew!=8))return -2;
        for(int j=0;j<n;j++)evaluate(state,raw+3*steps*j,steps,slew,out+cols*j,log?log+3*steps*j:nullptr);
    }catch(const std::exception&){return -1;}
    return 0;
}
