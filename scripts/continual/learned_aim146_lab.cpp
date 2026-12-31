// One completed simulated offer per lane. The next aim is chosen in Python.
// Shared dependencies supply motor, vision and the separate grading routines.
extern "C" int aim146(const double* base,const double* w,const double* params,
                       const double* kernels,const double* settings,const double* noise,
                       const double* prelude,const double* lengths,int n,int mode,
                       double* saved,double* out,double* trace){
    using namespace lab96;
    try{
        for(int i=0;i<n;i++){
            const double* mechanic=settings+i*30;
            const double* body=mechanic[0]>.5 ? mechanic+3 : nullptr;
            Rig87 rig{};
            rig.court.reset(params+i*192);
            rig.motor.setup(body,kernels+99*i,mechanic[1],int(mechanic[2]));
            const double* initial=prelude+i*40*3;
            int len=int(lengths[i]);
            if(len<1 || len>40)throw std::logic_error("bad preparation");
            double buf[26*22];
            for(int k=0;k<len+36;k++)
                rig.court.step(initial+3*std::min(k,len-1),buf,true,rig.motor,true);
            rig.court.last=0.; rig.court.j=0;
            Lesson learner{};
            double* state=saved+i*(taps+1);
            std::copy(state,state+taps,learner.weights.begin());
            learner.updates=int(state[taps]);
            T origin{};
            std::copy(initial+3*(len-1),initial+3*len,origin.begin());
            practice(rig,base,w,noise+7*steps*i,learner,mode,out+i*24,
                     trace+i*steps*obs_size,origin);
            std::copy(learner.weights.begin(),learner.weights.end(),state);
            state[taps]=learner.updates;
        }
    }catch(const std::exception&){return -1;}
    return 0;
}
