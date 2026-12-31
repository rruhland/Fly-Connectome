// CL2014. Increment the existing simulator with a measured pitch displacement.
// Only experimental simulation. There is no control or driver interface here.
#include "field_court.cpp"

extern "C" void observed(void* storage,const double* relative,int n,int len,double* output){
    auto* lanes=static_cast<Court*>(storage);
    for(int i=0;i<n;i++){
        auto& lane=lanes[i];
        auto& s=lane.cfg.initial;
        // An observed trajectory already contains backlash, delay and jitter.
        // Do not apply an additive servo transient or wave a second time.
        s.sign=0.;
        for(int a=0;a<3;a++){
            for(auto& w:s.gains[a])w=1.;
            for(int k=0;k<2;k++)for(auto& w:lane.cfg.positive[k][a])w=0.;
        }
        for(int j=0;j<len;j++){
            size_t t=size_t(i)*len+j;
            Q endpoint{};
            for(int a=1;a<=3;a++){
                double start=(lane.q[a]-s.ready[a])/(rad*tick);
                double end=relative[3*t+a-1];
                endpoint[a]=end+.96*(end-start);
                // Court::step uses b + .04 * (a-b) as the last pitch and b
                // at .96 of the tick. Solve for a to reach the endpoint
                // with b at the interpolated position. This is linear at all
                // 22 samples including .96 and 1.0, up to roundoff.
                lane.ref[(lane.j+9)%10][a]=.04*start+.96*end;
            }
            lane.step(endpoint.data(),output+26*22*t,true);
        }
    }
}
