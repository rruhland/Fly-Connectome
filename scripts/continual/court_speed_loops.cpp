// CL1989. Only the isolated TT29 approach and TT1220 stand forecasts.
#include <mujoco/mujoco.h>
#include <cmath>

using Drive = int (*)(double*, const double*, const double*, double, double,
                      const double*, const double*, const double*, double, double,
                      const double*, const double*);

static void air_step(const mjModel* m, mjData* d, const double* scales) {
    double spin[3];
    const double* v = d->qvel;
    mju_rotVecQuat(spin, v + 3, d->qpos + 3);
    const double drag = scales[0] * std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    double* f = d->xfrc_applied + 6;
    for (int k = 0; k < 3; ++k) {
        const int j = (k + 1) % 3, l = (k + 2) % 3;
        f[k] = drag * v[k] + scales[1] * (spin[j]*v[l] - spin[l]*v[j]);
        f[k+3] = scales[2] * spin[k];
    }
    mj_step(m, d);
}

// Return the number of substeps, negative for no accepted departure.
extern "C" int approach(const mjModel* m, mjData* d, const double* scales,
                        Drive drive, double now, double dt, double start, double eta,
                        const double* coeff, const double* center,
                        const double* velocity, const double* quat) {
    int steps = 0;
    bool touched = false;
    while (now <= start + eta + .055) {
        if (!drive(d->xfrc_applied + 12, d->qpos + 7, d->qvel + 6, now, dt,
                   coeff, center, velocity, start, eta, nullptr, quat)) return 0;
        air_step(m, d, scales);
        now += dt;
        ++steps;
        bool touching = false;
        for (int i = 0; i < d->ncon; ++i) {
            if (d->contact[i].efc_address >= 0) {
                touching = true;
                break;
            }
        }
        if (touched && !touching) return d->qvel[1] > -.5 ? -steps : steps;
        touched |= touching;
    }
    return -steps;
}

extern "C" int stand(const mjModel* m, mjData* d, const double* scales,
                     int steps, int fixed) {
    for (int i = 0; i < steps; ++i) {
        air_step(m, d, scales);
        for (int j = 0; j < d->ncon; ++j) {
            const mjContact& c = d->contact[j];
            if (c.efc_address >= 0 && (c.geom[0] == fixed || c.geom[1] == fixed)) return j;
        }
    }
    return -1;
}
