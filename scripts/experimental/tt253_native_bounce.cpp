#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

extern "C" bool first_bounce(const mjModel* model, mjData* state, const int* surface,
                             int nsurface, int net, int steps, double width, double length,
                             double height, double radius, double drag_scale, double lift_scale,
                             double torque_scale, double* result) noexcept {
    for (int i = 0; i < steps; ++i) {
        double spin[3];
        mju_rotVecQuat(spin, state->qvel + 3, state->qpos + 3);
        const double* v = state->qvel;
        const double drag = drag_scale * std::sqrt((v[0]*v[0] + v[1]*v[1]) + v[2]*v[2]);
        double* f = state->xfrc_applied + 6;
        f[0] = drag*v[0] + lift_scale*(spin[1]*v[2] - spin[2]*v[1]);
        f[1] = drag*v[1] + lift_scale*(spin[2]*v[0] - spin[0]*v[2]);
        f[2] = drag*v[2] + lift_scale*(spin[0]*v[1] - spin[1]*v[0]);
        for (int j = 0; j < 3; ++j) f[j+3] = torque_scale*spin[j];
        mj_step(model, state);
        for (int j = 0; j < state->ncon; ++j) {
            const mjContact& c = state->contact[j];
            if (c.efc_address < 0) continue;
            if (c.geom[0] == net || c.geom[1] == net) return false;
            bool is_surface = false;
            for (int k = 0; k < nsurface; ++k)
                if (c.geom[0] == surface[k] || c.geom[1] == surface[k]) is_surface = true;
            if (!is_surface) continue;
            if (std::abs(c.frame[2]) < .55 || c.pos[2] < height - .035) return false;
            if (c.pos[1] < -length - 1e-7 || c.pos[1] >= 0. || std::abs(c.pos[0]) > width + 1e-7)
                return false;
            std::copy_n(c.pos, 3, result);
            return true;
        }
        if (state->qpos[1] < -length - radius || state->qpos[2] < height - .04) break;
    }
    return false;
}
