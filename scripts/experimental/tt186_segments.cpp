// Native microsteps of the stock grasped body, reused at multiple-shooting nodes.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" void tt186_segment(mjModel* m, const mjData* ref, mjData* w,
 const int* dof, const int* joint, const double* step, const double* lo,
 const double* hi, double no_load, int sub, int racket, const double* initial,
 const double* rates, int ticks, int last, double* out, double* stats) {
    mj_copyData(w,m,ref);
    const int nq=m->nq, nv=m->nv;
    if(initial) {
        mju_copy(w->qpos,initial,nq); mju_copy(w->qvel,initial+nq,nv);
        mju_copy(w->ctrl,initial+nq+nv,6);
    }
    double force[12];mju_copy(force,m->actuator_forcerange,12);
    for(int i=0;i<15;++i) stats[i]=0;
    for(int k=0;k<ticks;++k) for(int j=0;j<(k==ticks-1?last:sub);++j) {
        double raw[5];
        for(int i=0;i<6;++i) {
            const double rate=(i<5)?rates[5*k+i]:0.;
            w->ctrl[i]=std::clamp(w->ctrl[i]+step[i]*std::clamp(rate,-.8,.8),lo[i],hi[i]);
            const double speed=w->qvel[dof[i]]/no_load;
            m->actuator_forcerange[2*i]=force[2*i]*std::clamp(1.+speed,0.,1.);
            m->actuator_forcerange[2*i+1]=force[2*i+1]*std::clamp(1.-speed,0.,1.);
            if(i<5) {
                raw[i]=m->actuator_gainprm[mjNGAIN*i]*w->ctrl[i]+m->actuator_biasprm[mjNBIAS*i]
                    +m->actuator_biasprm[mjNBIAS*i+1]*w->qpos[joint[i]]+m->actuator_biasprm[mjNBIAS*i+2]*w->qvel[dof[i]];
                stats[i]=std::max(stats[i],std::abs(rate));
            }
        }
        mj_step(m,w);
        for(int i=0;i<5;++i) {
            const double cap=raw[i]>=0?m->actuator_forcerange[2*i+1]:-m->actuator_forcerange[2*i];
            stats[5+i]=std::max(stats[5+i],std::abs(w->actuator_force[i]));
            stats[10+i]+=std::abs(raw[i])>cap+1e-8 ? 1. : 0.;
        }
    }
    mju_copy(m->actuator_forcerange,force,12);
    mju_copy(out,w->qpos,nq);mju_copy(out+nq,w->qvel,nv);mju_copy(out+nq+nv,w->ctrl,6);
    mj_kinematics(m,w);mj_comPos(m,w);mj_comVel(m,w);
    double* p=out+nq+nv+6;
    mju_copy(p,w->geom_xpos+3*racket,3);
    for(int j=0;j<3;++j) p[3+j]=w->geom_xmat[9*racket+3*j+2];
    mj_objectVelocity(m,w,mjOBJ_GEOM,racket,p+6,0);
}
