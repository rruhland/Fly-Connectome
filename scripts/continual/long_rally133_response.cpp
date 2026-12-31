// Offline evaluation of the learned velocity response, with no simulator access.
// Packed inputs are s = [f(6), q, dq, ref, last] and z = [goal, velocity, delta].
#include <cmath>
#include <algorithm>
using std::clamp;

static inline double bend(double t,double width) {
    double r=clamp(t,0.,width);
    return .5*r*r/width + std::max(0.,t-width);
}

extern "C" void evaluate(int n, int mult, const double* s, const double* z,
                        const double* w, const double* limits, double* out) {
    for (int i=0;i<n;i++,z+=11,out+=25) {
        const double* x = s+(i/mult)*26;
        const double t = clamp(60*x[2]+z[10],7.,39.);
        const int j = static_cast<int>(t);
        // Each curve joins the measured system's current request to a contact
        // position and contact rate. The ramps integrate a linear rate transition.
        double r[5],u[5],q[44][5],v[5];
        for(int a=0;a<5;a++){
            q[0][a]=x[6+a];
            v[a]=x[11+a];
            r[a]=x[16+a];
            u[a]=(z[a]-r[a]-3.5*z[5+a]-x[21+a])/(t-4.5);
            out[20+a]=0.;
        }
        for(int k=1;k<=j+2;k++){
            const double start = bend(k,2.), end = bend(k-t+5.5,4.);
            const double stop = bend(k-t-1.,3.);
            const double* p = q[k-1];
            for(int a=0;a<5;a++){
                const double* b=w+22*a;
                const double ref=x[16+a]+(k-start)*x[21+a]+(start-end)*u[a]+(end-stop)*z[5+a];
                const double h=clamp(ref,limits[5+a],limits[10+a]);
                const double target=r[a]+clamp(h-r[a],-.8*limits[a],.8*limits[a]);
                double center=b[0]+b[9]*(target-p[a])+b[10]*(r[a]-p[a]);
                double m=b[11];
                r[a]=target;
                for(int l=1;l<=3;l++){
                    center+=p[l]*b[l];
                    m+=p[l]*b[11+l];
                }
                for(int l=0;l<5;l++){
                    center+=v[l]*b[4+l];
                    m+=v[l]*b[15+l];
                }
                const double ex=center-m;
                const double upper=ex+b[20],lower=ex-b[20],square=b[21]*b[21];
                const double speed=m+.5*(std::sqrt(upper*upper+square)-std::sqrt(lower*lower+square));
                q[k][a]=p[a]+speed;
                if(k>=j-1) out[20+a]=std::max(out[20+a],std::abs(q[k][a]-target));
            }
            for(int a=0;a<5;a++) v[a]=q[k][a]-p[a];
        }
        for(int a=0;a<5;a++){
            for(int l=0;l<4;l++) out[5*l+a]=q[j-1+l][a];
        }
    }
}
