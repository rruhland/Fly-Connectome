// CL2086. Simulation forcing only. No control, transport, or hardware.
#include "fast_impact.cpp"
#include "wrist_clock79.hpp"
#include <cstring>

namespace {
using Counts = wrist79::Pitch;
constexpr int steps = 20;
constexpr double dt = 1./(30*steps);

struct Signed {
    double future[3][11]{};
    bool decreased[3]{};
    Counts read(const double* k, const Counts& request, const Counts& previous) {
        Counts end{};
        for (int axis = 0; axis < 3; ++axis) {
            const double du = request[axis] - previous[axis];
            decreased[axis] |= (du < 0.);
            const int branch = du <= 0 ? 0 : (decreased[axis] ? 1 : 2);
            const auto* kernel = k + 11*(3*branch + axis);
            auto& window = future[axis];
            for (int j = 0; j < 10; ++j) window[j] = window[j+1] + du*kernel[j];
            window[10] += du*kernel[10];
            end[axis] = window[0];
        }
        return end;
    }
};
}

extern "C" int margin86(const double* params, const double* kernel, const double* body,
                        const double* commands, double receipt, int n, int ticks, int emit,
                        double* result) {
    Setup config{};
    std::memcpy(&config, params, sizeof(config));
    wrist79::Body law{};
    if (body) {
        std::memcpy(&law, body, sizeof(law));
        if (!law.valid()) return -1;
    }
    const V zero = pose(config.ready, config.coef).p;
    const bool flexible = config.modes[0].g || config.modes[1].g;
    for (int i=0; i<n; ++i) {
        auto a = config.modes[0], b = config.modes[1];
        wrist79::Clock actuator{};
        Signed kernel_state{};
        Counts previous{}, q{};
        double z = 0, height = 0;
        for (int j=0; j<ticks; ++j, commands+=3) {
            const Counts u{commands[0], commands[1], commands[2]};
            const auto initial = q;
            Counts end{};
            if (!body) end = kernel_state.read(kernel,u,previous);
            const bool write = j >= ticks-emit;
            if (!write && !flexible && j+1 < ticks-emit) {
                if (body) {
                    actuator.step(law, previous, receipt);
                    q = actuator.step(law, u, 1./30-receipt);
                } else q = end;
                previous = u;
                continue;
            }
            for (int m=0; m<steps; ++m) {
                const auto prior_q = q;
                if (body) {
                    const auto pre = std::clamp(receipt-m*dt, 0., dt);
                    if (pre > 0) q = actuator.step(law, previous, pre);
                    if (dt-pre > 0) q = actuator.step(law, u, dt-pre);
                } else {
                    for (int k=0; k<3; ++k)
                        q[k] = initial[k] + (end[k]-initial[k])*((m+1.)/steps);
                }
                auto angles = config.ready;
                double rate = 0.;
                for (int k=0; k<3; ++k) {
                    angles[k+1] += rad*tick*q[k];
                    rate = std::max(rate, std::abs(q[k]-prior_q[k])/dt);
                }
                if (body) for (double speed : actuator.velocity()) rate=std::max(rate,std::abs(speed));
                const auto frame = pose(angles,config.coef);
                const double now = frame.p[2] - zero[2];
                const double speed = (now-z)/dt;
                z = now;
                const double value = flexible ? now + frame.n[2]*(a.advance(dt,speed)+b.advance(dt,speed)) : now;
                if (write) {
                    const double row[] = {q[0],q[1],q[2],value,(value-height)/dt,frame.n[2],rate*tick};
                    std::copy_n(row,7,result);
                    result += 7;
                }
                height = value;
            }
            previous = u;
        }
    }
    return 0;
}
