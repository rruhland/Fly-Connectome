// Recurrent population. Drive::delta will combine the updated bias with CL2096.
namespace first142 {
using namespace learned96;
struct History {
    std::array<double,12> history{};
    void observe(double h,double v,double y,T ref,T rate,T q,T dq,const double* w,double* out) {
        double z=sat((h-.065)/.10), a=sat(v/1.4), movement=sat(avg(dq)/5.);
        double delta=sat((avg(ref)-avg(q))/14.), u=sat(avg(rate)/6.);
        double x[]={z,a,z*a,delta,u,movement,sat(y/.014),std::abs(a),
                    (rate[0]-rate[2])/10.,z*delta,a*u,a*movement};
        auto prior=history;
        for(int i=0;i<12;i++)history[i]=std::tanh(.63*prior[i]+.37*prior[(i+3)%12]
                                  -.52*prior[(i+9)%12]+.64*x[i]);
        std::copy(w,w+48,out);
        for(int k=0;k<3;k++)for(int i=0;i<12;i++)out[k*16]+=w[48+12*k+i]*history[i];
    }
};
}
