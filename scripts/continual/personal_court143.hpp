// Fixed, single-offer memory map. All data are local to the simulation.
// Histories used by the display cannot flow into the learner.
struct Court143 {
    double base[106], drive[48], physical[192], kernel[99], lens[96*7];
    double skill[10], score[15], issued[96*26], truth[96*26], events[96*5];
    double after[5];
};
static_assert(sizeof(Court143)==6619*sizeof(double));
static Court143 app143{};

static void hold143(Rig87 x, const std::array<double,3>& ref){
    double read[26*22];
    x.court.observe(read);
    std::array<double,3> prev{read[6],read[7],read[8]};
    double distance=0.,vertical=0.,peak=0.,busy=0.;
    for(int j=0;j<15;j++){
        x.court.step(ref.data(),read,true,x.motor,false);
        for(int k=0;k<22;k++){
            const auto s=read+26*k;
            double norm=0.;
            for(int i=0;i<3;i++){
                double d=s[6+i]-prev[i];
                norm+=d*d;
                if(i==2)vertical+=std::abs(d);
                prev[i]=s[6+i];
                peak=std::max(peak,std::abs(s[2+i]));
            }
            distance+=std::sqrt(norm);
            busy+=norm>1.e-14;
        }
    }
    double out[]={distance*1000.,vertical*1000.,peak,busy,prev[2]};
    std::copy(out,out+5,app143.after);
}
