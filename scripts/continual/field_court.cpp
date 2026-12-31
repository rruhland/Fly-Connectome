// CL1953. One state per lane, no shared clock or input tape. Simulator only.
// Reuse the locked geometry, oscillator and sliding-contact arithmetic.
#include "fast_impact.cpp"
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

namespace {
struct FieldConfig {
    Setup initial; V spin; double mu, damping, ratio;
    // Additive response to positive increments after / before the first decrease.
    double positive[2][3][8];
};
static_assert(sizeof(FieldConfig)==192*sizeof(double));

struct Sample {
    double time;
    Q encoder; // Counts relative to Ready, not raw kinematic radians
    V center, normal, ball, velocity;
    double flex, alive, ordinal, lift, radius, closing, apparent, free_z;
};
static_assert(sizeof(Sample)==26*sizeof(double));

struct Court {
    FieldConfig cfg;
    Mode modes[2];
    V zero, p, v, spin, n0, face;
    double z, last, travel, onset, sign, hit_time, flex, free_z;
    Q q, reading, ref[10];
    int j, first_down[3], ordinal;
    bool alive;
    void reset(const double* params) {
        std::memcpy(&cfg,params,sizeof(cfg));
        const auto& s=cfg.initial;
        modes[0]=s.modes[0]; modes[1]=s.modes[1];
        zero=pose(s.ready,s.coef).p;
        p=s.p; free_z=p[2]; v=s.v; spin=cfg.spin; n0=s.n; face=s.face;
        z=s.z; last=0; travel=0; sign=0; onset=-100; hit_time=-1;
        flex=modes[0].x*modes[0].g+modes[1].x*modes[1].g;
        q=s.ready;
        for(int i=0;i<5;i++) q[i]+=s.origin[i]*rad*tick*((i==0||i==4)?1:s.gains[i-1][8]);
        reading=q;
        for(auto& r:ref) r=s.origin;
        for(auto& down:first_down) down=0x7fffffff;
        j=0; ordinal=0; alive=true;
    }
    Q counts() const {
        Q result;
        for(int i=0;i<5;i++)result[i]=(reading[i]-cfg.initial.ready[i])/(rad*tick);
        return result;
    }
    void observe(double* buffer, double lift=0, double radius=0, double closing=0, double e=0) const {
        Sample s{(cfg.initial.at+last)*(1./30),counts(),face,n0,p,v,flex,
                 double(alive),double(ordinal),lift,radius,closing,e,free_z};
        std::memcpy(buffer,&s,sizeof(s));
    }
    const Q& issued(int t) const { return ref[(t+10)%10]; }
    // Positive and negative step responses share their asymptote.
    double extra(int t,int i) const {
        double sum=0;
        for(int m=t;m>=0 && m>t-8;m--){
            double delta=issued(m)[i]-issued(m-1)[i];
            if(delta>0)sum+=delta*cfg.positive[m<first_down[i-1]][i-1][t-m];
        }
        return sum;
    }
    void step(const double* u, double* samples, bool dense) {
        const Setup& s=cfg.initial;
        const double c=cos(s.tilt),sn=sin(s.tilt);
        std::memcpy(ref[j%10].data(),u,sizeof(Q));
        const double delta=u[1]-issued(j-1)[1];
        if(delta*travel<=0){
            if(std::abs(travel)>=4 && (j+.21-onset)*1000/30>=s.wave[11][0]){
                onset=j+.21;
                sign=s.sign*(travel>0?1:-1);
            }
            travel=0;
        }
        travel+=delta;
        Q mid{},end{};
        for(int i:{0,4})end[i]=q[i]+.65*(s.ready[i]+u[i]*rad*tick-q[i]);
        for(int i=1;i<=3;i++){
            if(u[i]<issued(j-1)[i])first_down[i-1]=std::min(j,first_down[i-1]);
            const double* w=s.gains[i-1];
            double b=0,a=0,old=0;
            for(int k=0;k<9;k++){
                double weight=w[k]-old;
                b+=weight*issued(j-1-k)[i];
                a+=weight*issued(j-k)[i];
                old=w[k];
            }
            b+=extra(j-1,i); a+=extra(j,i);
            mid[i]=s.ready[i]+b*rad*tick;
            end[i]=mid[i]+.04*(a-b)*rad*tick;
        }
        // At most one accepted impact per interval (45 ms refractory period).
        double lift=0,radius=0,closing=0,apparent=0;
        for(int k=1;k<=22;k++){
            if(dense)lift=radius=closing=apparent=0;
            double f=k==5?.21:k==21?.96:(k-(k>5)-(k>21))/20.;
            bool gravity=k!=6 && k!=22;
            double t=j+f,dt=(t-last)/30;
            last=t;
            for(int i:{0,4})reading[i]=q[i]+(end[i]-q[i])*std::max(0.,(f-.21)/.79);
            for(int i=1;i<=3;i++)
                reading[i]=f<=.96?q[i]+(mid[i]-q[i])*(f/.96):mid[i]+(end[i]-mid[i])*((f-.96)/.04);
            const double age=(t-onset)*1000/30;
            if(age>0 && age<s.wave[11][0]){
                int m=1;
                while(s.wave[m][0]<age)m++;
                auto lo=s.wave[m-1],hi=s.wave[m];
                double r=(age-lo[0])/(hi[0]-lo[0]);
                for(int i=1;i<=3;i++)reading[i]+=rad*sign*(lo[i]+r*(hi[i]-lo[i]));
            }
            auto frame=pose(reading,s.coef);
            V base=frame.p-zero;
            double speed=(base[2]-z)/dt;
            z=base[2];
            flex=0;
            for(auto& mode:modes)flex+=mode.advance(dt,speed);
            auto [x,y,b]=frame.n;
            double h=sqrt(x*x+b*b);
            V n={c*x-sn*y*x/h,c*y+sn*h,c*b-sn*y*b/h};
            V next=base+n*flex;
            double gap0=dot(p-face,n0)-.026;
            if(gravity)v[2]-=9.81/600;
            p=p+v*dt;
            free_z=p[2];
            V rel=p-next;
            double gap=dot(rel,n)-.026;
            if(alive && gap0>=0 && gap<0){
                V off=rel-n*dot(rel,n);
                double r=sqrt(dot(off,off));
                double speed_n=(dot(next-face,n)-dot(rel,n-n0))/dt;
                double approach=dot(v,n)-speed_n;
                double now=(s.at+j+f)*(1./30);
                if(r>.076 || (approach<0 && now-hit_time<.045)){
                    alive=false;
                }else if(approach<0){
                    p=p+n*(1.e-8-gap);
                    double material=s.elastic, b=-approach*cfg.damping;
                    if (b>0) {
                        double target=std::log1p(b)-b, lo=0, hi=std::min(1.,1./b);
                        for (int it=0;it<48;it++) {
                            double x=(lo+hi)*.5;
                            if (std::log1p(-b*x)+b*x>target) lo=x;
                            else hi=x;
                        }
                        material=(lo+hi)*.5;
                    }
                    double recoil=cfg.ratio*(1+4*r*r/(.076*.076));
                    apparent=(material-recoil)/(1+recoil);
                    v=v-n*((1+apparent)*approach);
                    {
                        struct { double mu,elastic; } s{cfg.mu,apparent};
                        #include "sliding_impact.inc"
                    }
                    ordinal++; hit_time=now; lift=speed_n; radius=r; closing=-approach;
                }
            }
            if(p[2]<-.08)alive=false;
            face=next; n0=n;
            if(dense || k==22){
                observe(samples,lift,radius,closing,apparent);
                samples+=26;
            }
        }
        q=end;
        j++;
    }
};
static_assert(std::is_trivially_copyable_v<Court>);
}

extern "C" int lane_bytes(){ return sizeof(Court); }
extern "C" void begin_lanes(void* mem,const double* p,int n,double* out){
    auto* lanes=static_cast<Court*>(mem);
    for(int i=0;i<n;i++){
        new(lanes+i) Court{};
        lanes[i].reset(p+192*i);
        lanes[i].observe(out+26*i);
    }
}
extern "C" void move_lanes(void* mem,const double* commands,int n,int len,int dense,double* out){
    auto* lanes=static_cast<Court*>(mem);
    int width=dense?22:1;
    for(int i=0;i<n;i++)for(int j=0;j<len;j++){
        size_t k=size_t(i)*len+j;
        lanes[i].step(commands+5*k,out+26*width*k,dense);
    }
}
