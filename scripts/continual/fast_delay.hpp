// CL1878. Called per encoder before the slow learner changes its coefficients.
// The prediction uses the prior and commands already issued at the last read.
struct FastDelay {
    A m{}, d{}, r{}, variance{.49,.49,.49};
    int updates=0;
    void receive(const double *w, const double du[3][8], const A &change) {
        for(int i=0; i<3; ++i) {
            double baseline=0;
            for(int j=0; j<8; ++j) baseline += w[8*i+j]*du[i][j]/tick;
            const double x=m[i]-baseline, y=change[i]/tick;
            const double forecast=baseline+d[i]*x+r[i];
            const double k=variance[i]*x/(.75*.75+variance[i]*x*x);
            d[i]=clamp(d[i]+k*clamp(y-forecast,-3.,3.),-.75,1.5);
            variance[i]=(1-k*x)*variance[i]+.01;
            r[i]=clamp(.5*(y-baseline-d[i]*x),-1.5,1.5);
            m[i]=baseline;
        }
        ++updates;
    }
    double rate(int i, const double *a, double position, double velocity) const {
        const int mode=int(a[7]);
        if(!updates || mode==0) return 0.;
        const int j=mode==4 ? (i+1)%3 : i;
        double local=d[j], shared=(d[0]+d[1]+d[2])/3., residual=r[j];
        if(mode==2) { local=1.; shared=velocity/8.; residual=position/24.; }
        if(mode==5) local=shared=0.;
        if(mode==6) residual=0.;
        return (mode==3 ? -1.:1.)*clamp(a[8]*local+a[9]*shared+a[10]*residual,-2.,2.);
    }
};
