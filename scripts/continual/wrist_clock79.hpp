// CL2079. Offline pitch simulation only. Times are seconds, distances are encoder
// counts relative to Ready. No paddle, camera, policy, real bus or device limits.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace wrist79 {
using Pitch = std::array<double, 3>; // shoulder, elbow, wrist flex
struct Axis {
    double delay_ms, omega, damping, slack, bias, gain, acceleration, reaction;
};
struct Body {
    std::array<Axis, 3> axis;
    double first_order, positive_ms, coalesce_ms;
    bool valid() const {
        for (const auto& p : axis) {
            if (!(0 <= p.delay_ms && p.delay_ms <= 140 &&
                  1 <= p.omega && p.omega <= 150 && .1 <= p.damping && p.damping <= 2 &&
                  0 <= p.slack && p.slack <= 20 && std::abs(p.bias) <= 1 &&
                  .25 <= p.gain && p.gain <= 2 && 0 < p.acceleration && p.acceleration <= 1e5 &&
                  std::abs(p.reaction) <= 1)) return false;
        }
        return axis[1].reaction == 0 && (first_order == 0 || first_order == 1) &&
               positive_ms >= 0 && positive_ms <= 100 && positive_ms == std::floor(positive_ms) &&
               coalesce_ms >= 0 && coalesce_ms <= 100 && coalesce_ms == std::floor(coalesce_ms);
    }
};
static_assert(sizeof(Body) == 27 * sizeof(double));

struct Clock {
    static constexpr int span = 144;
    static constexpr double h = .001, max_speed = 100 * 4096. / 360.;
    std::array<Pitch, span> history{};
    int cursor = 0, lock = 0;
    std::array<int, 3> waiting{-1, -1, -1};
    // x, v refer to last full integration boundary. phase is in ms.
    Pitch x{}, v{}, a{}, accepted{};
    double phase = 0;

    Pitch position() const {
        Pitch q{};
        const double t = phase * h;
        for (int i = 0; i < 3; i++) q[i] = x[i] + t * (v[i] + .5 * t * a[i]);
        return q;
    }
    Pitch velocity() const {
        Pitch out{};
        for (int i = 0; i < 3; i++) out[i] = v[i] + phase * h * a[i];
        return out;
    }

    // Latch only at left boundaries. Reading an intermediate point therefore
    // cannot backdate the next requested change into this integration interval.
    void begin(const Body& law, const Pitch& requested) {
        if (lock == 0 && requested != accepted) {
            accepted = requested;
            lock = int(law.coalesce_ms);
        }
        if (lock > 0) --lock;
        auto& latest = history[cursor];
        for (int i : {1, 0, 2}) {
            if (waiting[i] < 0 && accepted[i] != 0)
                waiting[i] = accepted[i] > 0 ? int(law.positive_ms) : 0;
            latest[i] = waiting[i] > 0 ? 0 : accepted[i];
            if (waiting[i] > 0) --waiting[i];
            const auto& p = law.axis[i];
            const int whole = int(p.delay_ms);
            const int slot = (cursor + span - whole) % span;
            const double direct = history[slot][i];
            const double past = history[(slot + span - 1) % span][i];
            const double target = direct + (p.delay_ms - whole) * (past - direct);
            // Bounded gravity/load bias cannot move a stationary zero target.
            const double gap = p.gain * target - x[i] + p.bias * p.slack;
            const double error = gap - std::clamp(gap, -p.slack, p.slack);
            auto limit_speed = [](double speed) { return std::clamp(speed, -max_speed, max_speed); };
            if (law.first_order) {
                v[i] = limit_speed(p.omega * error);
                a[i] = 0;
            } else {
                const double reaction = i == 1 ? 0. : p.reaction * a[1];
                const double force = p.omega * (p.omega * error - 2 * p.damping * v[i]) - reaction;
                const double accel = std::clamp(force, -p.acceleration, p.acceleration);
                a[i] = std::clamp(accel, (-max_speed - v[i]) / h, (max_speed - v[i]) / h);
            }
        }
        cursor = (cursor + 1) % span;
    }

    // Use one fixed law per Clock. Supply the current absolute reference offsets
    // on every step, unchanged during holds. These limits are simulation guards.
    Pitch step(const Body& law, const Pitch& target, double dt = .010) {
        if (!law.valid() || !(dt >= 0 && dt <= 5)) throw std::invalid_argument("body or elapsed");
        for (double r : target)
            if (!(std::abs(r) <= 512)) throw std::invalid_argument("simulation reference");
        if (dt == 0) return position();
        double end = phase + 1000 * dt;
        while (end >= 1. - 1e-10) {
            if (phase == 0) begin(law, target);
            for (int i = 0; i < 3; i++) {
                x[i] += h * (v[i] + .5 * h * a[i]);
                v[i] += h * a[i];
            }
            phase = 0;
            end -= 1;
        }
        if (end > 1e-10) {
            if (phase == 0) begin(law, target);
            phase = end;
        }
        return position();
    }
};
} // namespace wrist79
