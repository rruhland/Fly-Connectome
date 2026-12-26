// CL1277. Offline only. Fork CL1253/1272 after the resting prefix.
// All joint inputs are absolute issued offsets in encoder counts.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using V = std::array<double,3>;
V operator+(V a,V b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
V operator-(V a,V b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
V operator*(V a,double b) { return {a[0]*b,a[1]*b,a[2]*b}; }
double dot(V a,V b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
constexpr double rad = 3.14159265358979323846/180, tick = 360./4096;
using Q = std::array<double,5>;

struct Frame { V p,n; };
Frame pose(const Q& q,const double *coef) {
    const V k{0,0,1},l{cos(q[0]),-sin(q[0]),0},v{-l[1],l[0],0};
    V basis[13]={{1,0,0},{0,1,0},k,l,v};
    double a=0;
    for(int i=0;i<3;i++){
        a-=q[i+1];
        basis[5+2*i]=v*cos(a)+k*sin(a);
        basis[6+2*i]=v*(-sin(a))+k*cos(a);
    }
    basis[11]=l*cos(q[4])+basis[10]*sin(q[4]);
    basis[12]=l*(-sin(q[4]))+basis[10]*cos(q[4]);
    Frame out{};
    for(int i=0;i<13;i++){
        out.p=out.p+basis[i]*coef[2*i];
        out.n=out.n+basis[i]*coef[2*i+1];
    }
    return out;
}
struct Mode {
    double w,d,g,x,v;
    double advance(double dt,double base){
        double e=exp(-d*dt), c=e*cos(w*dt), s=e*sin(w*dt)/w;
        double y=(c+d*s)*x+s*(v-base);
        v=base+(c-d*s)*(v-base)-s*(w*w+d*d)*x;
        x=y;
        return x*g;
    }
};
struct Setup {
    Q ready;
    double coef[26],gains[3][9],wave[12][4],sign,at,tilt,elastic;
    Q origin;
    V p,v,n,face;
    double z;
    Mode modes[2];
};
static_assert(sizeof(Setup)==(5+26+27+48+4+5+12+1+10)*sizeof(double));

int simulate(const Setup& s,const double* u,int len,double* hits,int limit) {
    Mode modes[]={s.modes[0],s.modes[1]};
    const V zero=pose(s.ready,s.coef).p;
    const double c=cos(s.tilt),sn=sin(s.tilt);
    V p=s.p,v=s.v,n0=s.n,face=s.face;
    double z=s.z,last=0,travel=0,onset=-100,sign=0;
    int count=0;
    Q q=s.ready;
    for(int i=0;i<5;i++) q[i]+=s.origin[i]*rad*tick*((i==0||i==4)?1:s.gains[i-1][8]);
    for(int j=0;j<len;j++){
        auto issued=[&](int k,int i){return k<0?s.origin[i]:u[5*k+i];};
        double delta=issued(j,1)-issued(j-1,1);
        if(delta*travel<=0){
            if(std::abs(travel)>=4 && (j+.21-onset)*1000/30>=s.wave[11][0]){
                onset=j+.21;
                sign=s.sign*(travel>0?1:-1);
            }
            travel=0;
        }
        travel+=delta;
        Q mid{},end{};
        for(int i:{0,4})
            end[i]=q[i]+.65*(s.ready[i]+issued(j,i)*rad*tick-q[i]);
        for(int i=1;i<=3;i++){
            const double* w=s.gains[i-1];
            double b=0,a=0,old=0;
            for(int k=0;k<9;k++){
                double weight=w[k]-old;
                b+=weight*issued(j-1-k,i);
                a+=weight*issued(j-k,i);
                old=w[k];
            }
            mid[i]=s.ready[i]+b*rad*tick;
            end[i]=mid[i]+.04*(a-b)*rad*tick;
        }
        for(int k=1;k<=22;k++){
            double f=k==5?.21:k==21?.96:(k-(k>5)-(k>21))/20.;
            bool gravity=k!=6 && k!=22;
            double t=j+f, dt=(t-last)/30;
            last=t;
            Q a;
            for(int i:{0,4}) a[i]=q[i]+(end[i]-q[i])*std::max(0.,(f-.21)/.79);
            for(int i=1;i<=3;i++)
                a[i]=f<=.96?q[i]+(mid[i]-q[i])*(f/.96):mid[i]+(end[i]-mid[i])*((f-.96)/.04);
            const double age=(t-onset)*1000/30;
            if(age>0 && age<s.wave[11][0]){
                int m=1;
                while(s.wave[m][0]<age) m++;
                auto lo=s.wave[m-1],hi=s.wave[m];
                double r=(age-lo[0])/(hi[0]-lo[0]);
                for(int i=1;i<=3;i++)a[i]+=rad*sign*(lo[i]+r*(hi[i]-lo[i]));
            }
            auto frame=pose(a,s.coef);
            V base=frame.p-zero;
            double speed=(base[2]-z)/dt,flex=0;
            z=base[2];
            for(auto& mode:modes) flex+=mode.advance(dt,speed);
            auto [x,y,b]=frame.n;
            double h=sqrt(x*x+b*b);
            V n={c*x-sn*y*x/h,c*y+sn*h,c*b-sn*y*b/h};
            V next=base+n*flex;
            double gap0=dot(p-face,n0)-.026;
            if(gravity)v[2]-=9.81/600;
            p=p+v*dt;
            V rel=p-next;
            double gap=dot(rel,n)-.026;
            if(count){
                auto hit=hits+5*(count-1);
                hit[1]=std::max(hit[1],p[2]-hit[4]);
            }
            if(gap0>=0 && gap<0){
                V off=rel-n*dot(rel,n);
                double r=sqrt(dot(off,off));
                if(r>.076) return count;
                double lift=(dot(next-face,n)-dot(rel,n-n0))/dt;
                double approach=dot(v,n)-lift;
                if(approach<0){
                    double now=(s.at+j+f)*(1./30);
                    if(count && now-hits[5*(count-1)+3]<.045) return count;
                    if(count>=limit) return count;
                    p=p+n*(1.e-8-gap);
                    v=v-n*((1+s.elastic)*approach);
                    auto hit=hits+5*count++;
                    hit[0]=lift; hit[1]=0; hit[2]=r; hit[3]=now; hit[4]=p[2];
                }
            }
            if(p[2]<-.08) return count;
            face=next; n0=n;
        }
        q=end;
    }
    return count;
}
}

extern "C" void impact(const double* params,const double* u,int n,int len,int limit,double* out){
    Setup s;
    __builtin_memcpy(&s,params,sizeof(Setup));
    for(int i=0;i<n;i++)
        simulate(s,u+i*5*len,len,out+i*5*limit,limit);
}
