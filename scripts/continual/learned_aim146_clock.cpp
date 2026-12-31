// Rig92 has already been constructed. Give its CL2087 body the original
// bounded preparation at full temporal resolution before observing the start.
extern "C" int prepare146(void* mem,const double* p,const double* law,int kind,
                          const double* prep,int len,double* result){
    auto& s=*static_cast<Rig92*>(mem);
    if(s.next!=1 || s.seen!=0. || s.last_ack!=0.)return -1;
    return init87(&s.rig,p,nullptr,law,.007602,kind,prep,len,result);
}
