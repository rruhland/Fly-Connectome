// CL2027. Single free ball on a precycled simulated arm. No feedback or resets.
#include "field_court.cpp"

extern "C" void release(const double* p,const double* tape,int before,int steps,int ball,double* out) {
    Court lane{};
    lane.reset(p);
    lane.alive=false;
    double unused[26];
    for (int i=0; i<before; ++i) lane.step(tape+i*5,unused,false);
    if (ball) {
        lane.p=lane.cfg.initial.p;
        lane.v=lane.cfg.initial.v;
        lane.free_z=lane.p[2];
        lane.alive=true;
    }
    for (int i=0; i<steps; ++i) lane.step(tape+(i+before)*5,out+26*22*i,true);
}
