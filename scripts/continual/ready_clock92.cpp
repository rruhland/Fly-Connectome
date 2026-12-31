// CL2092. Continue the CL2087 field with arbitrary sample and receipt times.
// The field retains all 22 original physics boundaries. No camera resampling
// or gravity substep is caused by an encoder sample or receipt.
namespace {
struct Rig92 {
    Rig87 rig{};
    int next=1;
    double phase=0., seen=0., last_ack=0.;
};
double phase92(int k){
    return k==5?.21:k==21?.96:(k-(k>5)-(k>21))/20.;
}
}
extern "C" int bytes92(){return sizeof(Rig92);}
extern "C" int reset92(void* mem,const double* p,const double* law,int kind,double* row){
    try {
        auto& s=*new(mem) Rig92{};
        s.rig.court.reset(p);
        s.rig.motor.setup(law,nullptr,.007602,kind);
        double neutral[3]{}, block[22*26];
        // Same zero approach tick and 36 settling ticks as CL2087.
        for(int i=0;i<37;i++)s.rig.court.step(neutral,block,true,s.rig.motor,true);
        s.rig.court.last=0.; s.rig.court.j=0;
        s.rig.court.observe(row);
        return 0;
    }catch(const std::exception&){return -1;}
}
extern "C" int accept92(void* mem,double ack,const double* u){
    try {
        auto& s=*static_cast<Rig92*>(mem);
        if(!(s.seen<=ack && ack<=s.seen+.05 && s.last_ack<=s.rig.court.last/30.+1e-12))
            return -1;
        auto& motor=s.rig.motor;
        motor.begin(u);
        motor.receipt=ack-s.rig.court.j/30.;
        s.last_ack=ack;
        return 0;
    }catch(const std::exception&){return -1;}
}
extern "C" int read92(void* mem,double now,int capacity,double* rows,double* encoder){
    try {
        auto& s=*static_cast<Rig92*>(mem);
        if(!(s.seen<=now && now<=10.))return -1;
        auto& court=s.rig.court;
        auto& motor=s.rig.motor;
        int n=0;
        while((court.j+phase92(s.next))*(1./30)<=now){
            if(n>=capacity)return -1;
            court.step(nullptr,rows+26*n++,true,motor,false,s.next,s.next,s.phase);
            s.phase=phase92(s.next);
            if(++s.next==23){
                s.next=1;
                s.phase=0.;
                motor.receipt-=1./30;
            }
        }
        // The earlier target continues to physically act until the receipt.
        // Inspect a fractional encoder position without mutating the field.
        auto snapshot=motor;
        const double left=s.phase/30.;
        auto measured=snapshot.position(left,std::max(left,now-court.j/30.));
        for(int i=0;i<3;i++)encoder[i]=measured[i];
        s.seen=now;
        return n;
    }catch(const std::exception&){return -1;}
}
