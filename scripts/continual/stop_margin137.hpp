// Direct extra response. Cost is accumulated separately in the offline field.
namespace margin137 {
using namespace learned96;
T respond(const double* w, T requested, T rate, T reference, T q, T dq) {
    T gap{}, out{};
    double activity = 0.;
    for (int j=0; j<3; ++j) {
        gap[j] = reference[j]+requested[j]-q[j];
        activity += gap[j]*gap[j];
    }
    activity = std::min(1.5, activity/1024.);
    for (int j=0; j<3; ++j) {
        const double features[] = {gap[j]/24., dq[j]/9., requested[j]/12., rate[j]/12.,
            avg(gap)/24., avg(dq)/9., activity*gap[j]/24., activity*avg(gap)/24.};
        double z = 0.;
        for (int k=0; k<8; ++k) z += w[j*8+k]*features[k];
        out[j] = limit(requested[j]+std::clamp(z, -4., 4.), reference[j], rate[j]);
    }
    return out;
}

struct Stats {
    int n=0;
    double total=0., peak=0., steps=0., largest=0., shoulder=0.;
    void record(T ref,T q,T u) {
        double gap=0., motion=0.;
        for (int k=0; k<3; ++k) {
            double e=ref[k]+u[k]-q[k];
            gap+=e*e;
            motion+=u[k]*u[k];
        }
        ++n;
        total+=gap; peak=std::max(peak,gap);
        steps+=motion; largest=std::max(largest,motion);
    }
    void write(double* out) const {
        out[0]=total/std::max(1,n); out[1]=peak;
        out[2]=steps/std::max(1,n); out[3]=largest;
        out[4]=shoulder;
    }
};
}
