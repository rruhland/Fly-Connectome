// Mirrors the public movement readout in soft_stop131.py.
namespace smooth131 {
using namespace learned96;
constexpr int extra=24;
T evaluate(const double* w,T requested,T rate,T reference,T q,T dq,double age){
    age=std::clamp((age-.038)/.097,0.,1.6);
    T error{};
    for(int k=0;k<3;k++)error[k]=reference[k]-q[k];
    T u{};
    for(int k=0;k<3;k++){
        double x[]={requested[k],rate[k],error[k],dq[k],
                    avg(requested),avg(rate),avg(error),avg(dq)};
        double base=0.,voluntary=0.;
        for(int j=0;j<8;j++){
            base+=w[j]*x[j]; voluntary+=w[8+j]*x[j];
        }
        for(int j=0;j<4;j++)voluntary+=w[16+4*int(k>0)+j]*x[j];
        u[k]=limit(requested[k]+.028*base+.18*age*voluntary,reference[k],rate[k]);
    }
    return u;
}

// Offline grade. No member is visible to the policy.
struct Cost {
    double turns=0.,distance=0.,travel=0.,last_step=0.,z=0.,start_z=0.,lo=0.,hi=0.;
    double harsh=0.;
    int steps=0;
    void held(const double* buf,T before){
        for(int k=0;k<22;k++){
            double next=buf[k*26+8];
            travel+=std::abs(next-z);
            lo=std::min(lo,next); hi=std::max(hi,next); z=next;
        }
        for(int k=0;k<3;k++)distance+=std::abs(buf[21*26+2+k]-before[k]);
        steps++;
    }
};
}
