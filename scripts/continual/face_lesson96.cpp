// Offline simulator and training only. Preceded by the CL2087 physical field
// and the CL2065 grade in the same translation unit.
#include "face_lesson96.hpp"
#include <vector>
namespace lab96 {
using namespace learned96;
using practice65::steps;
using practice65::Grade;
using practice65::outputs;
constexpr int obs_size=26;

struct Point {double h,x,u,y;};

Point project(const double* s){
    // Perspective of the two centers in approximate short-exposure practice.
    double z=s[14]-.152, a=.49-s[12], b=1./std::max(.05,a-.079*z);
    double zz=s[8]+.006*s[11]-.152, aa=.49-s[6], bb=1./std::max(.05,aa-.079*zz);
    double ball=565.*(z+.079*a)*b;
    double face=565.*(zz+.079*aa)*bb;
    double l=565.*(s[13]+.043)*b;
    return {ball-face,l-565.*(s[7]+.043)*bb,l,face};
}

struct Eye {
    bool active=false,locked=false,expired=false;
    int last=-100;
    double stamp=0.,u=0.,h=0.,v=0.,x=0.,dx=0.,y=0.;
    bool expose(int j,const double* noise,const Point* history){
        int middle=static_cast<int>(noise[0]);
        bool fresh=false;
        if(middle>=8 && middle+8<=j*20){
            double height=0.,horizontal=0.,gap=0.,face=0.;
            for(int k:{-8,-4,0,4,8}){
                auto& f=history[j*20-middle+k];
                height+=f.h; horizontal+=f.u; gap+=f.x; face+=f.y;
            }
            double depth=(.2*height+noise[2]-noise[6])*noise[4];
            double right=(.2*horizontal+noise[3])*noise[4];
            double width=(.2*gap+noise[3])*noise[4];
            double dt=noise[1]-stamp;
            if(depth>-.005 && depth<.31 && std::abs(width)<.19){
                if(dt>=.010 && dt<=.100 && last>=0){
                    v=(depth-h)/dt;
                    dx=(right-u)/dt;
                    fresh=true;
                    if(!expired && !locked && v<-.45 && depth<noise[5] && dt<=.070)
                        active=locked=true;
                }
                y=(.2*face-history[0].y+noise[6])*noise[4];
                last=j; h=depth; u=right; x=width; stamp=noise[1];
            }
        }
        if(active && j-last>4){active=false; expired=true;}
        return fresh;
    }
};

void practice(Rig87 state,const double* prior,const double* w,const double* noise,Lesson& saved,
              int mode,double* out,double* trace){
    Point history[steps*20+1]{};
    double buf[22*26];
    state.court.observe(buf);
    history[0]=project(buf);
    Drive brain{};
    Lesson learn=mode==1 || mode==2?Lesson{}:saved;
    Eye eye{};
    Grade score{};
    T ref{},rate{},q{},dq{},dd{},old_acc{};
    int start=steps,end=steps;
    double rough=0.,effort=0.;
    for(int j=0;j<steps;j++){
        bool fresh=eye.expose(j,noise+j*7,history);
        T u{},change{};
        if(eye.active){
            if(start==steps)start=j;
            change=brain.delta(w,learn,mode,eye.h,eye.v,eye.y,eye.stamp,fresh,ref,rate,q,dq);
            u=brain.issue(prior,change,eye.h,eye.v,eye.x,eye.dx,fresh,ref,rate,q,dq);
        }
        if(eye.expired && end==steps)end=j;
        if(trace){
            const double head[]={double(eye.active),double(fresh),eye.h,eye.v,eye.x,eye.dx,
                eye.y,eye.stamp,q[0],q[1],q[2],dq[0],dq[1],dq[2],
                ref[0],ref[1],ref[2],rate[0],rate[1],rate[2],
                change[0],change[1],change[2],u[0],u[1],u[2]};
            static_assert(sizeof(head)==obs_size*sizeof(double));
            std::copy(head,head+obs_size,trace+j*obs_size);
        }
        for(int k=0;k<3;k++){
            ref[k]+=u[k];
            double d=u[k]-rate[k];
            score.rough+=(d-dd[k])*(d-dd[k]);
            score.energy+=u[k]*u[k];
            dd[k]=d;
        }
        rate=u;
        state.court.step(ref.data(),buf,true,state.motor,false);
        int index=j*20;
        for(int t=0;t<22;t++){
            const double* sensor=buf+26*t;
            if(t!=4 && t!=20)history[++index]=project(sensor);
            if(!eye.expired)score.observe(sensor);
        }
        for(int k=0;k<3;k++){
            double value=std::nearbyint(buf[21*26+2+k]),speed=value-q[k];
            double acc=speed-dq[k],jerk=acc-old_acc[k];
            if(!eye.expired || j<=end+4){
                rough+=jerk*jerk;
                effort+=speed*speed;
            }
            dq[k]=speed; q[k]=value; old_acc[k]=acc;
        }
        if(!trace && j>=end+4)break;
    }
    score.report(out,start,end);
    out[0]+=.45*(out[1]>=1)+.55*(out[1]>=2)+.55*(out[1]>=3)
             -.00013*rough-.000025*effort;
    if(mode!=1 && mode!=2)saved=learn;
}
}

extern "C" int face96_trials(const double* base,const double* w,int nw,const double* params,
                              const double* kernels,const double* settings,const double* noise,
                              int groups,int offers,int mode,double* out,double* trace,double* end){
    using namespace lab96;
    try{
        for(int i=0;i<groups;i++){
            const double* mechanic=settings+i*30;
            const double* body=mechanic[0]>.5 ? mechanic+3 : nullptr;
            std::vector<Lesson> saved(nw);
            for(int j=0;j<offers;j++){
                int a=i*offers+j;
                Rig87 rig{};
                rig.court.reset(params+a*192);
                rig.motor.setup(body,kernels+99*i,mechanic[1],int(mechanic[2]));
                T zero{};
                double pre[26*22];
                // Neutral approach. Match the phase of the 1 ms integration.
                for(int k=0;k<37;k++)rig.court.step(zero.data(),pre,true,rig.motor,true);
                rig.court.last=0.; rig.court.j=0;
                for(int k=0;k<nw;k++){
                    int dest=k*groups*offers+a;
                    practice(rig,base,w+k*width,noise+7*steps*a,saved[k],mode,out+dest*outputs,
                             trace?trace+dest*steps*obs_size:nullptr);
                    if(end){
                        const auto& z=saved[k];
                        std::copy(z.weights.begin(),z.weights.end(),end+dest*(taps+1));
                        end[dest*(taps+1)+taps]=z.updates;
                    }
                }
            }
        }
    }catch(const std::exception&){return -1;}
    return 0;
}
