// Compiled after the CL1953 field with its actuator substitution.
namespace {
struct Rig87 {
    Court court;
    motion87::Motor motor;
};
static_assert(std::is_trivially_copyable_v<Rig87>);
}
extern "C" int size87(){return sizeof(Rig87);}
extern "C" int init87(void* mem,const double* p,const double* kernel,const double* model,
                       double ack,int kind,const double* prep,int len,double* result){
    try{
        auto& s=*new(mem) Rig87{};
        s.court.reset(p);
        s.motor.setup(model,kernel,ack,kind);
        for(int i=0;i<len;i++)
            s.court.step(prep+3*i,result+26*22*i,true,s.motor,true);
        s.court.last=0.;
        s.court.j=0;
        s.court.observe(result+26*22*len);
        return 0;
    }catch(const std::exception&){return -1;}
}
extern "C" int step87(void* mem,const double* u,int len,double* output){
    try{
        auto& s=*static_cast<Rig87*>(mem);
        for(int i=0;i<len;i++)
            s.court.step(u+3*i,output+26*22*i,true,s.motor,false);
        return 0;
    }catch(const std::exception&){return -1;}
}
