// CL2115. Privileged, open-loop feasibility search. Never an actor.
// Compiled after the unaltered CL2087 moving court with the optional recoil term.
#include <random>

namespace beam115 {
constexpr int horizon = 120, target = 8;
using Vec = std::array<double, 3>;
using Tape = std::array<Vec, horizon>;

struct State {
    Rig87 world;
    Tape tape{};
    Vec rate{}, u{};
    int count = 0, t = 0;
    double peak=0, z=0, cost=0, merit=0, launch=0, current=0, minimum=1.;
    bool advance(Vec wanted) {
        auto room=[](double d){return std::min({8.,d,std::floor((d+4)*.5)});};
        for (int i=0;i<3;i++) {
            rate[i]=std::clamp(std::nearbyint(wanted[i]),std::max(rate[i]-4.,-room(34+u[i])),
                                std::min(rate[i]+4.,room(34-u[i])));
            u[i]+=rate[i];
        }
        tape[t++]=u;
        double buf[26*22];
        world.court.step(u.data(),buf,true,world.motor,false);
        for(int j=0;j<22;j++) {
            auto s=buf+j*26;
            if(!s[19])return false;
            if(s[23]>0){
                // The first impact precedes the motion. Require the previous
                // powered hit to qualify before branching on another one.
                if((s[20]>=3 && peak<.045) || s[21]<=.05)return false;
                z=s[14]; peak=0.; launch=s[17]; current=s[21];
                if(launch<.936)return false;
            }
            double gap=-.026;
            for(int i=0;i<3;i++)gap+=(s[12+i]-s[6+i])*s[9+i];
            peak=std::max(peak,std::min(gap,s[14]-z));
            if(s[20]>=2 && peak>=.045 && count+2==s[20])++count;
        }
        return true;
    }

    void rank(double period) {
        const auto& w=world.court;
        double flight=2*launch/9.81;
        double y=w.p[1]+w.v[1]*(flight-(t/30.-w.hit_time));
        // Forecast a longitudinal miss on a stationary plane. Favor speeds
        // with enough headroom to continue, and penalize severe drift.
        double height=launch*launch/19.62;
        double need=std::min(.125,.5*9.81*std::pow(period/60.,2));
        double focus=std::min(height,need)-std::max(0.,height-need)*.25;
        double margin=std::min(.015,height-.045);
        minimum=std::min(minimum,margin);
        double alignment=std::abs(y-.008)*.41+.05*std::abs(w.v[1]);
        cost+=std::min(0.,margin-.005)-.0005*std::max(0.,std::abs(w.flex)-.007)*1e3;
        merit=focus+.32*margin+.12*minimum-alignment+.1*cost;
        merit-=.72*std::max(0.,std::abs(y)-.055);
    }
};

struct Result {
    int count=-1, end=0;
    double value=-100.;
    Tape tape{};
    void save(State s){
        // Brake and hold. Simulate long enough to check simultaneous height
        // and clearance, without shifting any prior impact or extending a run
        // using a predicted flight.
        int stop=s.t+2;
        int prior=s.count;
        while(s.t<std::min(stop+6,horizon) && s.count==prior && s.advance(Vec{})){}
        while(s.t<stop && s.t<horizon)s.advance(Vec{});
        if(s.count>count || (s.count==count && s.merit>value)){
            count=s.count; end=stop; value=s.merit; tape=s.tape;
            for(int j=stop;j<horizon;j++)tape[j]=s.u;
        }
    }
};

Result probe(Rig87 base,int start,int seed,int beam,int width,double period,const double* archive) {
    std::mt19937 gen(seed);
    auto draw=[&](){return std::uniform_real_distribution<double>(-1.,1.)(gen);};
    State init{base};
    init.t=start;
    std::vector<State> prev{init},next;
    Result winner;
    winner.save(init);
    for(int k=0;k<target && !prev.empty();k++) {
        next.clear();
        int candidate_count=beam*width;
        for(int j=0;j<candidate_count;j++){
            auto s=prev[j%prev.size()];
            double delay=s.world.court.v[2]/9.81;
            double step=30*(delay+std::sqrt(delay*delay+
                             2*std::max(0.,s.world.court.p[2]-.026)/9.81));
            double interval=std::clamp(step+(s.t/30.-s.world.court.hit_time)*30,6.,13.);
            double lag=draw()*1.4;
            Vec phase{},amplitude{},mean{};
            double wide=draw()>.35 ? 1.7:.8;
            for(int i=0;i<3;i++){
                phase[i]=lag+draw()*wide+(i==1?.35:.0);
                amplitude[i]=std::max(1.,10+draw()*4*wide);
                mean[i]=draw()*3.5*wide;
            }
            bool viable=true;
            for(int m=0;m<18 && s.t<horizon-9 && s.world.court.ordinal==k+1;m++){
                Vec aim;
                for(int i=0;i<3;i++){
                    double tempo=2*3.141592653589793/interval;
                    double a=std::cos(tempo*(m+.5-step+phase[i]));
                    aim[i]=a*amplitude[i]+mean[i]+draw()*wide;
                    if(j==0 && k==0 && s.t<60)
                        aim[i]=archive[3*s.t+i]-s.u[i];
                }
                if(!s.advance(aim)){viable=false;break;}
            }
            if(viable && s.world.court.ordinal==k+2){
                s.rank(period);
                next.push_back(s);
            }
        }
        int keep=std::min<int>(beam,next.size());
        std::partial_sort(next.begin(),next.begin()+keep,next.end(),
                     [](const State& a,const State& b){return a.merit>b.merit;});
        next.resize(keep);
        prev.swap(next);
        for(auto& s:prev)winner.save(s);
    }
    return winner;
}
}
extern "C" int solve115(const void* initial,int start,int seed,int beam,int width,double period,
                        const double* archive,double* actions){
    using namespace beam115;
    auto& base=*static_cast<const Rig87*>(initial);
    if(start<1 || start>30 || base.court.ordinal!=1 || base.court.j!=start)return -1;
    try{
        Result r=probe(base,start,seed,beam,width,period,archive);
        std::memcpy(actions,r.tape.data(),sizeof(Tape));
        return r.count;
    }catch(const std::exception&){return -2;}
}
