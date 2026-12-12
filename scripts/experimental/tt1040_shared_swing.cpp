// Training only. Advance each loaded arm once in the absence of a strike.
// The horizontal translations of free flight share its spin and velocity.
// At first plausible contact fork the full MuJoCo state for that translation.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using Vec = std::vector<double>;
struct Motor {
    std::array<double,5> previous;
    std::array<double,6> ref;
    std::array<double,11> delta{};
};

struct Bench {
    const mjModel *original;
    mjModel *m;
    const int *axes, *other, *id;
    const double *home, *lo, *hi, *inc;
    double drag, lift, limit;
    int micro;
    const double *setup;

    // Same causal feedback and force caps as TT951 on the current near arm.
    void control(mjData* d, Motor& r, const double* drive, int j) const {
        int t = j / micro;
        if (j % micro) return;
        if (t < 32) {
            double z[15];
            for (int k=0;k<5;k++) {
                int joint = m->actuator_trnid[2*axes[k]];
                double q = t ? d->qpos[m->jnt_qposadr[joint]] : setup[k];
                z[k] = q;
                z[k+5] = q-r.previous[k];
                z[k+10] = r.ref[k]-q;
                r.previous[k] = q;
            }
            for (int k=0;k<5;k++) {
                int a=axes[k];
                double pred=0.;
                for (int h=0;h<15;h++) pred+=setup[20+15*k+h]*z[h];
                double u=std::clamp(drive[5*t+k]-pred,-.8,.8);
                r.ref[k]=std::clamp(r.ref[k]+setup[15+k]*u,lo[a],hi[a]);
            }
        }
        for (int k=0;k<6;k++) {
            int a=axes[k];
            r.delta[a]=std::clamp((r.ref[k]-d->ctrl[a])/(micro*inc[a]),-.8,.8)*inc[a];
        }
        for (int k=0;k<5;k++) {
            int a=other[k];
            r.delta[a]=std::clamp((home[k]-d->ctrl[a])/micro,-.8*inc[a],.8*inc[a]);
        }
    }

    bool step(mjData *d,const Motor &r) const {
        for (int k=0;k<11;k++) d->ctrl[k]=std::clamp(d->ctrl[k]+r.delta[k],lo[k],hi[k]);
        const double* v=d->qvel+id[7];
        double spin[3], w[3];
        mju_rotVecQuat(spin,v+3,d->qpos+id[6]+3);
        mju_cross(w,spin,v);
        double speed=mju_norm3(v);
        int b=id[5];
        auto f=d->xfrc_applied+6*b;
        for(int k=0;k<3;k++) {
            f[k]=m->body_mass[b]*(-drag*speed*v[k]+lift*w[k]);
            f[k+3]=-.18*m->body_inertia[3*b+k]*spin[k];
        }
        for (int k=0;k<6;k++) {
            int a=axes[k];
            double u=d->qvel[m->jnt_dofadr[m->actuator_trnid[2*a]]]/limit;
            m->actuator_forcerange[2*a]=original->actuator_forcerange[2*a]*std::clamp(1.+u,0.,1.);
            m->actuator_forcerange[2*a+1]=original->actuator_forcerange[2*a+1]*std::clamp(1.-u,0.,1.);
        }
        mj_step(m,d);
        for(int k=0;k<6;k++)
            if(std::abs(d->qvel[m->jnt_dofadr[m->actuator_trnid[2*axes[k]]]])>limit) return false;
        return true;
    }

    // End expensive coupled physics at separation. Screen out cords and
    // marginal landings. Full TT951 is still needed for official labels.
    void flight(const mjData* d, int start, double* result) const {
        double p[3],v[3],spin[3],cross[3];
        mju_copy3(p,d->qpos+id[6]);
        mju_copy3(v,d->qvel+id[7]);
        mju_rotVecQuat(spin,d->qvel+id[7]+3,d->qpos+id[6]+3);
        mju_copy3(result+2,v);
        if(v[1]<=0.) return;
        double dt=m->opt.timestep;
        for(int j=start;j<120*micro;j++) {
            if(p[2]<=.78) {
                result[5]=p[0]; result[6]=p[1];
                result[0]=p[1]>0. && p[1]<1.37 && std::abs(p[0])<.7625;
                return;
            }
            if(p[1]>1.40 || std::abs(p[0])>1.0) return;
            if(std::abs(p[1])<.027 && p[2]<.9325) return;
            mju_cross(cross,spin,v);
            double speed=mju_norm3(v);
            for(int k=0;k<3;k++) {
                v[k]+=dt*(-drag*speed*v[k]+lift*cross[k]-(k==2 ? 9.81 : 0.));
                spin[k]*=1.-.18*dt;
                p[k]+=dt*v[k];
            }
        }
    }

    void impact(mjData* d,Motor r,const double* drive,int start,double *result) const {
        for(int j=start;j<std::min(120*micro,start+24);j++) {
            if(j>start) control(d,r,drive,j);
            if(!step(d,r)) return;
            bool hit=false;
            for(int c=0;c<d->ncon;c++) {
                const auto& s=d->contact[c];
                if(s.efc_address<0 || (s.geom[0]!=id[0] && s.geom[1]!=id[0])) continue;
                if(s.geom[s.geom[0]==id[0] ? 1 : 0]!=id[1]) return;
                hit=true;
            }
            if(!hit) {
                if(j>start) flight(d,j+1,result);
                return;
            }
            result[1]=start+1;
        }
    }

    void run(const mjData* source, mjData* d, mjData* fork, Vec &saved,
             const double* drive, const double* shift, int n, bool received, double *results) const {
        Motor r;
        std::copy_n(setup+5,5,r.previous.begin());
        std::copy_n(setup+10,5,r.ref.begin());
        r.ref[5]=source->ctrl[axes[5]];
        mj_copyData(d,m,source);
        double* p=d->qpos+id[6];
        // Keep the moving ball well away from the moving arm, on the same
        // flat panel for any remaining receive bounce.
        const double park = p[0] > 0 ? -.48 : .48;
        p[0]+=park;
        bool touching=false;
        std::vector<bool> done(n);
        int remaining=n;
        for(int j=0;j<32*micro && remaining;j++) {
            double x=p[0]-park,y=p[1],z=p[2];
            if(y< -1.94 || z<.70) break;
            control(d,r,drive,j);
            mj_getState(m,d,saved.data(),mjSTATE_INTEGRATION);
            if(!step(d,r)) break;
            bool table=false;
            for(int c=0;c<d->ncon;c++) {
                const auto& s=d->contact[c];
                if(s.efc_address<0 || (s.geom[0]!=id[0] && s.geom[1]!=id[0])) continue;
                int g=s.geom[s.geom[0]==id[0] ? 1 : 0];
                if((g==id[2] || g==id[3]) && std::abs(s.frame[2])>.55) table=true;
                else return;
            }
            if(table && !touching) {
                if(received) break;
                received=true;
            }
            touching=table;
            if(!received) continue;
            // mj_step stores geom_xpos/xmat from the beginning of the step.
            const auto o=d->geom_xpos+3*id[1];
            const auto R=d->geom_xmat+9*id[1];
            if(std::abs(o[1]-y)>.22 || std::abs(o[2]-z)>.10) continue;
            for(int i=0;i<n;i++) {
                if(done[i]) continue;
                double a=x+shift[2*i]-o[0], b=y+shift[2*i+1]-o[1], c=z-o[2];
                double h=a*R[2]+b*R[5]+c*R[8];
                if(std::abs(h)>.026) continue;
                double radius=std::sqrt(std::max(0.,a*a+b*b+c*c-h*h));
                double u=std::max(0.,radius-.076), v=std::max(0.,std::abs(h)-.006);
                if(u*u+v*v >= .02*.02) continue;
                done[i]=true;
                remaining--;
                mj_setState(m,fork,saved.data(),mjSTATE_INTEGRATION);
                fork->qpos[id[6]]=x+shift[2*i];
                fork->qpos[id[6]+1]=y+shift[2*i+1];
                impact(fork,r,drive,j,results+7*i);
            }
        }
    }
};
}

extern "C" void swing(const mjModel* original, const mjData* source,
                     const int* axes,const int* other,const int* id,
                     const double* home,const double* lo,const double* hi,const double* inc,
                     double drag,double lift,double limit,int micro,const double* setup,
                     const double* drives,int count,const double* shifts,int n,bool received,
                     double* out) {
    mjModel* m=mj_copyModel(nullptr,original);
    Bench b{original,m,axes,other,id,home,lo,hi,inc,drag,lift,limit,micro,setup};
    auto d=mj_makeData(m), fork=mj_makeData(m);
    Vec saved(mj_stateSize(m,mjSTATE_INTEGRATION));
    std::fill_n(out,7*n*count,0.);
    for(int k=0;k<count;k++)
        b.run(source,d,fork,saved,drives+k*160,shifts,n,received,out+7*n*k);
    mj_deleteData(fork);
    mj_deleteData(d);
    mj_deleteModel(m);
}
