// CL2086. Vertical feasibility only. Never chooses a joint movement.
#include <algorithm>
#include <cmath>

namespace {
constexpr double g = 9.81, rate = 600.;
struct Plate {
    const double* height;
    int count;
    double z(int step) const { return height[step % count]; }
    double speed(int step) const { return (z(step+1)-z(step))*rate; }
    int score(int initial, double incoming, double e) const {
        int segment = initial;
        double fraction = .5, descent = incoming;
        for (int hits=0; hits<24; ++hits) {
            const double lift = speed(segment);
            const double launch = (1+e)*lift + e*descent;
            if (lift <= .05 || descent + lift <= 0 || launch*launch < 2*g*.045) return hits;
            const double start = z(segment) + fraction * lift/rate;
            bool clears = false, contact = false;
            for (int j=1; j<=1200; ++j) {
                const double t = (j-fraction)/rate;
                const double rise = t*(launch-.5*g*t);
                const double gap = start + rise - z(segment+j);
                if (gap > 0.) {
                    clears |= std::min(rise,gap) >= .045;
                    continue;
                }
                if (!clears) return hits;
                // Begin at the previous knot with positive gap. The moving
                // plane is linear up to the next knot, so this root is exact.
                segment += j-1;
                const double before = t-1./rate;
                const double distance = std::max(0., start+before*(launch-.5*g*before)-z(segment));
                const double v = launch - g*before - speed(segment);
                const double root = std::sqrt(v*v+2*g*distance);
                const double dt = v<0 ? 2*distance/(root-v) : (v+root)/g;
                if (!(dt>=0 && dt<=1./rate + 1.e-9)) return -1;
                fraction = std::min(1.,dt*rate);
                descent = g*(before+dt) - launch;
                contact = true;
                break;
            }
            if (!contact) return -1;
        }
        return 24;
    }
};
} // namespace

extern "C" void flights86(const double* height, int n, double speed, double e, int* counts) {
    Plate plate{height,n};
    for (int i=0; i<n; ++i)
        for (int j=-1; j<=1; ++j)
            *counts++ = plate.score(i,speed+.03*j,e);
}
