// Direct resonant features for the active optical stream. Nominal 30 Hz clock.
#include <complex>

namespace learned121 {
using namespace learned96;
using C=std::complex<double>;
struct Traces {
    C z[5]{};
    bool seen{};
    double previous{},stamp{};
    static C pole(double f,double d){
        return std::polar(std::exp(-d/30.),2.*3.141592653589793*f/30.);
    }
    void add(const double *w,const Drive& base,Lesson& learnt,int mode,T& change,
             double h,double v,double t,bool fresh,const T& ref,const T& u,const T& dq){
        static const C poles[]={pole(3.,3.5),pole(3.9,3.5),pole(4.8,3.5),pole(3.,5.),pole(4.8,5.)};
        double pulse=0.;
        if(fresh){
            double dt=t-stamp;
            if(!seen)pulse=std::clamp(v,0.,1.4);
            else if(.010<=dt && dt<=.100)pulse=std::clamp((v-previous+9.81*dt-.42)/1.55,0.,1.4);
            previous=v; stamp=t; seen=true;
        }
        double motor=sat((.5*dq[0]+.32*dq[1]+.18*dq[2])/7.);
        double r=mode==3?-1.:1.;
        double x[16]={sat((h-.065)/.10),sat(v/1.4),avg(ref)/20.,avg(u)/6.,
                       sat(r*learnt.prediction(base.past,2)),sat(r*learnt.prediction(base.past,4))};
        for(int i=0;i<5;i++){
            z[i]=z[i]*poles[i]+(i<3?pulse:motor);
            double scale=i<3?1.:.35;
            x[6+2*i]=sat(scale*z[i].real());
            x[7+2*i]=sat(scale*z[i].imag());
        }
        for(int i=0;i<3;i++){
            double bias=0.;
            for(int j=0;j<16;j++)bias+=w[i*16+j]*x[j];
            change[i]+=18.*std::tanh(bias/6.);
        }
    }
};
}
