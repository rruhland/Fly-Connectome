// At 30 Hz. The predictor sees public pitch readings before that tick's request.
#include <complex>
namespace lab116 {
using namespace learned96;
using X=std::array<double,15>;
using Example=std::array<X,3>;
using C=std::complex<double>;

struct Book {
    Example weights{};
    std::array<Example,15> covariance{};
    int n{};
    void init(const double *prior,int mode){
        for(int i=0;i<3;i++)for(int k=0;k<15;k++){
            weights[i][k]=mode==4?0.:prior[15*i+k];
            covariance[k][i][k]=1./96.;
        }
    }

    void update(const Example& x,const T& q,const T& pose){
        for(int i=0;i<3;i++){
            auto& r=x[i];
            auto& w=weights[i];
            X z{};
            double scale=1.,err=.5*(q[i]-pose[i]);
            for(int k=0;k<15;k++){
                auto& v=covariance[k][i];
                double u=0.;
                for(int l=0;l<15;l++)u+=v[l]*r[l];
                z[k]=u;
                scale+=u*r[k];
                err-=w[k]*r[k];
            }
            for(int k=0;k<15;k++){
                double g=z[k]/scale;
                w[k]+=g*err;
                auto& v=covariance[k][i];
                for(int l=0;l<15;l++)v[l]-=g*z[l];
            }
        }
        n++;
    }
};

struct Tick {
    C bank[3][6]{};
    Example old[2]{};
    int seen=0;
    T pose[2]{};
    static C pole(int k){
        return std::exp(C(-1./.115,2.*3.141592653589793*(2.+2.*k))/60.);
    }
    T read(Book& book,const double *table,int mode,
           const T& ref,const T& rate,const T& q,const T& dq){
        static const C half[]={pole(0),pole(1),pole(2)};
        static const C full[]={half[0]*half[0],half[1]*half[1],half[2]*half[2]};
        auto& past=old[seen%2];
        auto& then=pose[seen%2];
        if(seen>=2 && mode!=2)book.update(past,q,then);
        then=q;
        T pred{};
        for(int i=0;i<3;i++){
            auto& x=past[i];
            x[0]=.5*(ref[i]-q[i]);
            x[1]=seen?rate[i]:0.;
            x[2]=seen?dq[i]:0.;
            for(int k=0;k<6;k++){
                C& state=bank[i][k];
                state=state*full[k%3]+half[k%3]*x[k/3+1];
                x[k+3]=.45*state.real();
                x[k+9]=.45*state.imag();
            }
            for(int k=0;k<15;k++){
                double w=book.weights[i][k];
                pred[i]+=(mode==3?2.*table[15*i+k]-w:w)*x[k];
            }
        }
        ++seen;
        return pred;
    }

    void add(Book& book,const double *table,const double* w,int mode,
             double h,double v,const T& ref,const T& rate,const T& q,const T& dq,T& change){
        T pred=read(book,table,mode,ref,rate,q,dq);
        double future=sat(((v+std::sqrt(v*v+19.62*std::max(0.,h-.026)))/9.81-.13)/.10);
        double z=sat((h-.065)/.10),s=sat(v/1.4);
        double mean=sat(avg(pred)/5.),dif=sat((avg(pred)-avg(dq))/5.);
        double x[]={1.,future,z,s,std::abs(s),avg(ref)/20.,avg(rate)/6.,sat((avg(ref)-avg(q))/14.),
                  mean,dif,mean*future,dif*future,mean*s,dif*s,
                  sat((pred[0]-pred[2])/5.),sat((2.*pred[1]-pred[2]-pred[0])/8.)};
        static_assert(sizeof(x)==features*sizeof(double));
        for(int i=0;i<3;i++){
            double y=0.;
            for(int j=0;j<16;j++)y+=x[j]*w[i*16+j];
            change[i]+=14.*std::tanh(y/6.);
        }
    }
};
}
