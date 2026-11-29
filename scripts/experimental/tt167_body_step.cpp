// Execute the existing nominal body observer loop without Python temporaries.
// Do not reorder arithmetic, fuse multiply/add, skip a solver step, or change
// a force limit. The plant and camera never enter this interface.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <vector>

extern "C" void advance_body(
    mjModel* model, mjData* data, const int* positions, const int* dofs,
    const int* motors, int count, int micro, const double* q,
    const double* reference, const double* low, const double* high,
    const double* limits, double no_load, double control_dt) {
    std::vector<double> increment(count);
    for (int j=0; j<count; ++j)
        increment[j] = (reference[j]-data->ctrl[motors[j]])/micro;
    for (int tick=0; tick<micro; ++tick) {
        for (int j=0; j<count; ++j) {
            const int motor=motors[j];
            data->ctrl[motor] = std::clamp(data->ctrl[motor]+increment[j],low[motor],high[motor]);
        }
        for (int j=0; j<count; ++j) {
            const int motor=motors[j];
            const double speed=data->qvel[dofs[j]]/no_load;
            model->actuator_forcerange[2*motor] = limits[2*j]*std::clamp(1.+speed,0.,1.);
            model->actuator_forcerange[2*motor+1] = limits[2*j+1]*std::clamp(1.-speed,0.,1.);
        }
        mj_step(model,data);
    }
    for (int j=0; j<count; ++j) {
        const double error=q[j]-data->qpos[positions[j]];
        data->qpos[positions[j]] += .40*error;
        data->qvel[dofs[j]] += (.12*error)/control_dt;
    }
}
