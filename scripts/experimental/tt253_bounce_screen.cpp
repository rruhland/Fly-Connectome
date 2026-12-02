#include <algorithm>
#include <cmath>
#include <limits>

// Integrate only live candidate trajectories. Keep the NumPy expression order.
extern "C" void bounce_screen(const double* positions, const double* velocities,
                              const double* spins, const double* target, int count,
                              double drag, double lift, double spin_decay, double net,
                              double top, double half_width, double half_length,
                              double* result) noexcept {
    constexpr double dt = .008;
    for (int i = 0; i < count; ++i) {
        double p[3], v[3], w[3];
        std::copy_n(positions + 3 * i, 3, p);
        std::copy_n(velocities + 3 * i, 3, v);
        std::copy_n(spins + 3 * i, 3, w);
        double crossing = -1.;
        result[i] = std::numeric_limits<double>::infinity();
        for (int step = 0; step < 114; ++step) {
            const double coeff = -drag * std::sqrt((v[0]*v[0] + v[1]*v[1]) + v[2]*v[2]);
            const double a[3] = {
                coeff*v[0] + lift*(w[1]*v[2] - w[2]*v[1]),
                coeff*v[1] + lift*(w[2]*v[0] - w[0]*v[2]),
                (coeff*v[2] + lift*(w[0]*v[1] - w[1]*v[0])) - 9.81
            };
            double next[3];
            for (int k = 0; k < 3; ++k)
                next[k] = p[k] + dt*(v[k] + (.5*dt)*a[k]);
            if (p[1] >= 0. && next[1] < 0.) {
                const double t = p[1] / (p[1] - next[1]);
                crossing = p[2] + t*(next[2] - p[2]);
            }
            if (p[2] > top && next[2] <= top) {
                const double t = (p[2] - top) / (p[2] - next[2]);
                const double x = p[0] + t*(next[0] - p[0]);
                const double y = p[1] + t*(next[1] - p[1]);
                if (crossing >= net - .025 && y <= .015 && y >= -half_length - .035 &&
                    std::abs(x) <= half_width + .035) {
                    const double dx = x - target[0], dy = y - target[1];
                    const double clearance = .45*std::max(0., net + .021 - crossing);
                    result[i] = std::sqrt(dx*dx + dy*dy)
                              + (clearance + .009*std::abs(velocities[3*i + 1] + target[2]));
                }
                break;
            }
            if (next[1] <= -half_length - .20) break;
            for (int k = 0; k < 3; ++k) {
                p[k] = next[k];
                v[k] += dt*a[k];
                w[k] *= 1. - spin_decay*dt;
            }
        }
    }
}
