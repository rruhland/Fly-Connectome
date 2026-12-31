// Two coordination directions. Public-side tracking and pitch counts only.
namespace pitch127 {
using namespace learned96;
struct History {
    double cross=0., energy=0.;
    T prev{};
    double smooth=0.;
    bool last=false;

    T command(const double* w,double h,double v,const T& ref,const T& rate,
              const T& q,const T& dq,Lesson& saved,int mode){
        double s=dq[0]-prev[0],e=dq[1]-prev[1];
        if(last && mode!=2){
            saved.weights[0]-=s*e;
            saved.weights[1]+=e*e;
            saved.updates++;
        }
        last=true;
        prev=dq;
        smooth+=.46*(dq[0]-smooth);
        const double z=sat((h-.065)/.10),a=sat(v/1.4);
        const double m=(mode==3?-1.:1.)*sat(
            (saved.weights[0]-.10*saved.weights[1])*5./(90.+saved.weights[1]),1.);
        const double x[]={1.,z,a,std::abs(a),z*a,avg(ref)/22.,avg(rate)/6.,
            sat((avg(ref)-avg(q))/14.),sat(avg(dq)/5.),ref[0]/26.,rate[0]/6.,
            dq[0]/4.,s/4.,e/6.,rate[1]/6.,dq[1]/6.,ref[1]/26.,
            sat((ref[0]-q[0])/16.),smooth/4.,m,m*a,m*rate[1]/6.,m*e/6.,m*z};
        static_assert(sizeof(x)==24*sizeof(double));
        double drive=0.,load=0.;
        for(int k=0;k<24;k++){
            drive+=w[k]*x[k];
            load+=w[24+k]*x[k];
        }
        const double lift=21.*std::tanh(drive/6.);
        const double share=21.*std::tanh(load/6.);
        return {lift-share,lift+.626*share,lift+.374*share};
    }
};
}
