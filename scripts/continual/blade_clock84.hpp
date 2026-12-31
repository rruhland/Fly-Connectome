// CL2084. Alternative to existing compliance, never an extra encoder response.
// Supply the resolved vertical velocity of the unbent center in metres/s.
#pragma once
#include <cmath>
#include <stdexcept>

namespace blade84 {
struct Spec {
    double omega, decay, share, lever; // damped rad/s, 1/s, fraction, m
    bool rotate, attached;
};
constexpr Spec rigid{1, 1, 0, .220, false, false};
constexpr Spec desk_shift{19.590118237217073, 4.82564550784612, .33, .220, false, false};
constexpr Spec desk_pitch{19.590118237217073, 4.82564550784612, .33, .220, true, true};
constexpr Spec mild{18.84955592153876, 1.8944516501989659, .67, .220, true, true};
constexpr Spec strong{23.876104167282428, 1.6754371534990524, .93, .220, true, true};
constexpr Spec blade_only{strong.omega, strong.decay, strong.share, strong.lever, true, false};
constexpr Spec models[]{rigid, desk_shift, desk_pitch, mild, strong, blade_only};

struct Shift {
    double normal, along, angle; // shift in initial local z and y (m), pitch about x (rad)
    bool attached; // gripper and lens share this displacement and rotation
};

struct Clock {
    double relative = 0., inertial_speed = 0.;
    // Exact transition for a constant resolved center velocity over this interval.
    Shift advance(const Spec& spec, double base_speed, double dt) {
        if (!(spec.omega > 0 && spec.omega <= 500 && spec.decay >= 0 && spec.decay <= 500 &&
              spec.share >= 0 && spec.share <= 1 && spec.lever > .01 && spec.lever <= 1 &&
              std::isfinite(base_speed) && dt > 0 && dt <= 1))
            throw std::invalid_argument("invalid blade model or interval");
        const double w = spec.omega, d = spec.decay;
        const double spring = w * w + d * d;
        const double r = inertial_speed - base_speed;
        const double attenuation = std::exp(-d * dt);
        const double c = std::cos(w * dt), s = std::sin(w * dt) / w;
        const double next = attenuation * (relative * c + (r + d * relative) * s);
        const double speed = base_speed + attenuation * (r * c - (d * r + spring * relative) * s);
        const double z = spec.share * next;
        if (!(std::abs(z) < .5 * spec.lever && std::isfinite(speed)))
            throw std::domain_error("outside local blade approximation");
        relative = next;
        inertial_speed = speed;
        // Shift and pitch alternatives have the same center. The hinge turns
        // local +y up toward +z, moving its normal toward -y.
        const double angle = std::asin(z / spec.lever);
        return {z, spec.lever * (std::cos(angle) - 1.), spec.rotate ? angle : 0., spec.attached};
    }
};
} // namespace blade84
