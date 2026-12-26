// CL1608. Fast offline rollouts of the public incremental body observer.
// Only advance() consumes actuator parameters. Motion control sees encoders.
#include <algorithm>
#include <array>
#include <cmath>
using A = std::array<double,3>;
using std::clamp;
namespace {
constexpr double tick = 360./4096;

struct Observer {
    double w[24], P[24][24];
    void learn(const double du[3][8], const A& change) {
        for(int j=0;j<3;j++){
            int first=8*j;
            double pred=0,den=1,gain[24]={};
            for(int k=0;k<8;k++){
                double x=du[j][k];
                pred+=w[first+k]*x;
                if(x) for(int i=0;i<24;i++) gain[i]+=P[i][first+k]*x;
            }
            for(int k=0;k<8;k++) den+=gain[first+k]*du[j][k];
            for(int i=0;i<24;i++){
                double d=gain[i]/den;
                w[i]+=d*(change[j]-pred);
                for(int k=0;k<24;k++) P[i][k]-=d*gain[k];
            }
        }
    }
    double body(int j) const { return w[8*j]+w[8*j+1]+w[8*j+2]; }
};
static_assert(sizeof(Observer)==600*sizeof(double));

// Continuous state and the latest public optical readout. No future data.
constexpr int features=11;
struct Controller {
    double du[3][8]={};
    A u{},v{},last{},origin{},static_body{};
    bool seen=false;
    A decision(Observer& model, const A& q, const double* x, int policy, int learning, double* receipt){
        A change{}, error{};
        for(int i=0;i<3;i++){
            change[i]=seen?q[i]-last[i]:0;
            error[i]=change[i];
            for(int k=0;k<8;k++) error[i]-=model.w[8*i+k]*du[i][k];
        }
        if(seen && learning!=2) model.learn(du,change);
        last=q;seen=true;
        A d{};
        double avg=(u[0]+u[1]+u[2])/3;
        double cap=policy && x && x[1]>.120-1./30 ? 4.:8.;
        for(int i=0;i<3;i++){
            double b=learning==1?static_body[i]:model.body(i);
            if(receipt){receipt[i]=b;receipt[i+3]=q[i];}
            if(!x) continue;
            double z=clamp((b-.45)/.32,-1.5,1.5);
            const double* a=x+2+features*i;
            double h=clamp((x[1]*30-1)/2.,0.,1.);
            double raw=a[0]+a[1]*z+a[2]*u[i]/24.+a[3]*v[i]/8.+a[4]*(u[i]-avg)/8.
                +a[5]*clamp((origin[i]+u[i]-q[i]/tick)/16.,-2.,2.)
                +a[6]*change[i]/(tick*8.)+a[7]*clamp(error[i]/(2*tick),-2.,2.)
                +a[8]*h+a[9]*v[i]*h/8.+a[10]*u[i]*h/24.;
            double delta=std::floor(raw+.32*v[i]-.10*u[i]+.5);
            if(policy==2 && x[1]>2./30) delta=v[i]-clamp(v[i],-4.,4.);
            auto room=[](double s){return std::min(s,std::floor((s+4)/2));};
            double lo=std::max({-cap,v[i]-x[0],-room(34+u[i]+std::min(0.,origin[i]))});
            double hi=std::min({cap,v[i]+x[0],room(34-u[i]-std::max(0.,origin[i]))});
            if(lo>hi) return {NAN,NAN,NAN};
            d[i]=clamp(delta,lo,hi);
        }
        for(int i=0;i<3;i++){
            v[i]=d[i];u[i]+=d[i];
            for(int k=7;k>0;k--) du[i][k]=du[i][k-1];
            du[i][0]=d[i]*tick;
        }
        return u;
    }
};

// The simulated arm receives the actual issued commands. Return its next pose.
struct Arm {
    double travel=0,perturb=0,onset=-100;
    A previous{};
    A advance(const double* p, int t, const double* tape){
        auto u=[&](int j,int i){return j<0 ? 0.:tape[5*j+1+i]-p[111+i];};
        double d=u(t,0)-u(t-1,0);
        if(d*travel<=0){
            if(std::abs(travel)>=4 && (t+.21-onset)*1000/30>=p[102]){
                onset=t+.21;
                perturb=p[106]*(travel>0?1:-1);
            }
            travel=0;
        }
        travel+=d;
        A q{};
        double ms=(t+1-onset)*1000/30;
        for(int i=0;i<3;i++){
            const double* w=p+31+9*i;
            double current=0;
            for(int k=0;k<9;k++) current+=u(t-k,i)*(w[k]-(k?w[k-1]:0.));
            q[i]=tick*(p[111+i]*w[8]+.04*current+.96*previous[i]);
            previous[i]=current;
            if(perturb && ms>0 && ms<p[102]){
                const double* a=p+58;
                while(a[4]<ms) a+=4;
                q[i]+=perturb*(a[i+1]+(ms-a[0])/(a[4]-a[0])*(a[i+5]-a[i+1]));
            }
        }
        return q;
    }
};
}

// Inputs indexed by write only for the current observation. The evaluator
// alone governs when exchanges begin and when no more commands may be sent.
extern "C" int drive(const double* p, const double* x, double* u, double* m, double* log,
                     int batch, int n, int start, int stop, int policy, int learning, int detail){
    for(int j=0;j<batch;j++){
        Observer& model=*reinterpret_cast<Observer*>(m+600*j);
        Arm arm;
        Controller actor;
        A q{};
        for(int i=0;i<3;i++){
            actor.origin[i]=p[111+i];
            actor.static_body[i]=model.body(i);
            q[i]=p[111+i]*p[39+9*i]*tick;
        }
        double* tape=u+5*n*j;
        for(int t=0;t<n;t++){
            double* receipt=log+((j*n+t)*(detail?9:3));
            for(int i=0;i<3;i++) receipt[i]=q[i];
            if(t>=start){
                A enc=q;
                for(double& a:enc) a=tick*std::floor(a/tick+.5);
                auto now=actor.decision(model,enc,t<stop?x+(j*(stop-start)+t-start)*35:nullptr,
                                        policy,learning,detail?receipt+3:nullptr);
                for(int i=0;i<3;i++){
                    if(!std::isfinite(now[i])) return 1;
                    tape[5*t+i+1]=p[111+i]+now[i];
                }
            }
            q=arm.advance(p,t,tape);
        }
    }
    return 0;
}
