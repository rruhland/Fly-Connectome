// Exact far-drive arithmetic only. No changes to candidate sets, solver or time.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

using V=std::array<double,3>;
extern "C" double scipy_cblas_ddot64_(int64_t, const double*, int64_t, const double*, int64_t);
extern "C" void scipy_cblas_dgemv64_(int, int, int64_t, int64_t, double, const double*,
                                    int64_t, const double*, int64_t, double, double*, int64_t);

static inline V cap(V x, double maximum) {
    // numpy.linalg.norm's 1D path on the reviewed NumPy/OpenBLAS ABI.
    double n=std::sqrt(scipy_cblas_ddot64_(3,x.data(),1,x.data(),1));
    const double f=std::min(1.,maximum/std::max(n,1.e-12));
    for (double& v:x) v *= f;
    return x;
}
static inline V position(const double* coeff, const double* centre, const double* velocity,
                         double start, double eta, double now) {
    const double elapsed=now-start;
    V x{};
    if (elapsed>=eta) {
        const double offset=elapsed-eta;
        const double follow=std::min(offset,.028);
        const double ramp=std::min(1.,(offset-follow)/.11);
        const double advance=follow+.11*(ramp-.5*std::pow(ramp,2.));
        for (int i=0;i<3;++i) x[i]=centre[i]+advance*velocity[i];
    } else {
        const double u=elapsed/eta;
        const double powers[6]={1.,u,u*u,std::pow(u,3.),std::pow(u,4.),std::pow(u,5.)};
        scipy_cblas_dgemv64_(101,112,6,3,1.,coeff,3,powers,1,0.,x.data(),1);
    }
    return x;
}

extern "C" int far_drive(double* force, const double* q, const double* v, double now, double dt,
                         const double* coefficients, const double* centre, const double* velocity,
                         double start, double eta, const double* home, const double* quat) {
    for (int i=0;i<7;++i) if (!std::isfinite(q[i])) return 0;
    for (int i=0;i<6;++i) if (!std::isfinite(v[i])) return 0;
    V linear{};
    if (!coefficients) {
        for (int i=0;i<3;++i) linear[i]=7.*(home[i]-q[i]);
        linear=cap(linear,.80*3.45);
        for (int i=0;i<3;++i) linear[i]=48.*(linear[i]-v[i]);
    } else {
        const V current=position(coefficients,centre,velocity,start,eta,now);
        const V previous=position(coefficients,centre,velocity,start,eta,now-dt);
        const V next=position(coefficients,centre,velocity,start,eta,now+dt);
        for (int i=0;i<3;++i) {
            const double speed=(current[i]-previous[i])/dt;
            const double accel=((next[i]-current[i])/dt-speed)/dt;
            linear[i]=accel+1600.*(current[i]-q[i])+76.*(speed-v[i]);
        }
    }
    linear=cap(linear,46.);
    for(int i=0;i<3;++i) linear[i]=v[i]+linear[i]*dt;
    linear=cap(linear,3.45);
    for(int i=0;i<3;++i) linear[i]=(linear[i]-v[i])/dt;
    linear=cap(linear,46.);

    V local{}, angular{};
    mju_subQuat(local.data(),quat,q+3);
    for(int i=0;i<3;++i) angular[i]=550.*local[i]-43.*v[i+3];
    angular=cap(angular,175.);
    for(int i=0;i<3;++i) angular[i]=v[i+3]+angular[i]*dt;
    angular=cap(angular,10.);
    for(int i=0;i<3;++i) angular[i]=(angular[i]-v[i+3])/dt;
    angular=cap(angular,175.);
    V world{};
    mju_rotVecQuat(world.data(),angular.data(),q+3);
    for(int i=0;i<3;++i) {
        force[i]=.65*linear[i];
        force[i+3]=.004*world[i];
    }
    return 1;
}
