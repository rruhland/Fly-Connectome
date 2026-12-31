// CL2083 offline mechanics. No action policy and no hardware interface.
#include "return_cycle65.cpp"
#include "wrist_clock79.hpp"
#include <limits>

namespace {
constexpr int N=10;
struct Node {
    double value=-std::numeric_limits<double>::infinity();
    std::array<int,N> path{};
};
// Dynamic programming over the first and last reference increment and the
// accumulated displacement. The zero-sum requirement closes each period.
struct Table {
    Node cell[81][17];
    Node& at(int s,int d){return cell[s+40][d+8];}
};
}

extern "C" double best83(const double* c,int n,double* out){
    Node best{};
    for(int first=-8;first<=8;first++){
        Table a{},b{};
        Table *p=&a,*q=&b;
        auto& base=p->at(first,first);
        base.value=c[first>0]*first;
        base.path[0]=first;
        for(int j=1;j<n;j++){
            *q=Table{};
            for(int s=-std::min(40,8*j);s<=std::min(40,8*j);s++){
                for(int last=-8;last<=8;last++){
                    const auto& x=p->at(s,last);
                    if(!std::isfinite(x.value))continue;
                    for(int d=std::max(-8,last-4);d<=std::min(8,last+4);d++){
                        if(std::abs(s+d)>8*(n-j-1))continue;
                        auto& y=q->at(s+d,d);
                        const double v=x.value+c[2*j+(d>0)]*d;
                        if(v>y.value){
                            y=x;
                            y.value=v;
                            y.path[j]=d;
                        }
                    }
                }
            }
            std::swap(p,q);
        }
        for(int last=std::max(-8,first-4);last<=std::min(8,first+4);last++){
            const auto& x=p->at(0,last);
            if(x.value>best.value)best=x;
        }
    }
    std::copy_n(best.path.begin(),n,out);
    return best.value;
}

extern "C" void motion83(const double* param,const double* kernel,const double* model,
                         const double* targets,int len,double* samples){
    wrist79::Body law{};
    if(model)std::memcpy(&law,model,sizeof(law));
    wrist79::Clock clock{};
    practice65::Body signed_body{};
    wrist79::Pitch prior{},q{},last{};
    Court face{};
    face.reset(param);
    const auto& s=face.cfg.initial;
    for(int i=0;i<len;i++){
        wrist79::Pitch u={targets[0],targets[1],targets[2]}, end{};
        targets+=3;
        if(!model)end=signed_body.next(kernel,u-prior);
        double t=0.;
        for(int j=1;j<=22;j++){
            const double phase=j==5?.21:j==21?.96:(j-(j>5)-(j>21))/20.;
            double after=phase/30, dt=after-t;
            if(model){
                constexpr double receipt=.01837;
                if(t<receipt)q=clock.step(law,prior,std::min(receipt,after)-t);
                if(after>receipt)q=clock.step(law,u,after-std::max(receipt,t));
            }else q=last+(end-last)*phase;
            Q angles=s.ready;
            for(int k=0;k<3;k++)angles[k+1]+=q[k]*rad*tick;
            const auto tool=pose(angles,s.coef);
            const auto center=tool.p-face.zero;
            const double speed=(center[2]-face.z)/dt;
            face.z=center[2];
            double flex=0;
            for(auto& mode:face.modes)flex+=mode.advance(dt,speed);
            const V final=center+tool.n*flex;
            const V v=(final-face.face)*(1./dt);
            const double row[]={i/30.+after,q[0],q[1],q[2],speed,v[2],dot(v,tool.n),final[2],
                                tool.n[0],tool.n[1],tool.n[2],flex};
            std::copy_n(row,12,samples);
            samples+=12;
            face.face=final;
            t=after;
        }
        last=q;
        prior=u;
    }
}
