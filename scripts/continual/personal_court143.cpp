// Browser boundary, never a physical actuator or a control participant.
extern "C" double* area143(){return app143.base;}
extern "C" int simulate143(int role){
    if(role<0 || role>2)return -1;
    auto& input=app143;
    auto valid=[](const auto& a){
        for(auto f:a)if(!std::isfinite(f))return false;
        return true;
    };
    if(!valid(input.kernel) || !valid(input.drive) || !valid(input.lens)
        || !valid(input.physical) || !valid(input.skill) || !valid(input.base))return -2;
    for(auto v:input.kernel)if(std::abs(v)>4.)return -3;
    for(auto v:input.skill)if(std::abs(v)>100000.)return -4;
    for(int j=0;j<96;j++){
        auto* y=input.lens+7*j;
        if(y[0]<0. || y[0]>60. || (y[0]>0. && y[1]+.00481>j/30.))return -5;
    }
    std::fill_n(input.events,96*5,0.);
    Rig87 rig{};
    rig.court.reset(input.physical);
    rig.motor.setup(nullptr,input.kernel,0.,2);
    learned96::T idle{};
    double tmp[26*22];
    for(int j=0;j<37;j++)rig.court.step(idle.data(),tmp,true,rig.motor,true);
    rig.court.last=0.; rig.court.j=0;
    learned96::Lesson lesson{};
    if(role==0){
        std::copy_n(input.skill,9,lesson.weights.begin());
        lesson.updates=int(input.skill[9]);
    }
    lab96::practice(rig,input.base,input.drive,input.lens,lesson,role,input.score,input.issued);
    std::copy_n(lesson.weights.begin(),9,input.skill);
    input.skill[9]=lesson.updates;
    if(!valid(input.issued) || !valid(input.events) || !valid(input.truth) ||
            !valid(input.skill) || !valid(input.score) || !valid(input.after))return -6;
    return 0;
}
