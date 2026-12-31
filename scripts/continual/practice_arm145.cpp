// Read-only observer on the completed controller output from CL2143.
// Restore the same body, replay those issued offsets, then hold for 15 reads.
static double rows145[111*22*26]{};
extern "C" __attribute__((export_name("movie145"))) double* movie145(){
    auto& input=app143;
    Rig87 rig{};
    rig.court.reset(input.physical);
    rig.motor.setup(nullptr,input.kernel,0.,2);
    learned96::T ref{};
    double buf[26*22];
    for(int j=0;j<37;j++)rig.court.step(ref.data(),buf,true,rig.motor,true);
    rig.court.last=0.; rig.court.j=0;
    const int end=int(input.score[14]);
    if(end<1 || end>96)__builtin_trap();
    for(int j=0;j<end+15;j++){
        if(j<end){
            for(int k=0;k<3;k++)ref[k]+=input.issued[j*26+23+k];
        }
        rig.court.step(ref.data(),rows145+j*22*26,true,rig.motor,false);
    }
    return rows145;
}
