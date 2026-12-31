// CL2103. Ordered batch of the original MuJoCo signed distances on a shadow.
#include <mujoco/mujoco.h>
#include <cmath>

struct Bounds {
    double center[3], extent[3];
    bool valid;
};

static Bounds bounds(const mjModel* m, const mjData* d, int id) {
    Bounds box{};
    int type = m->geom_type[id];
    if (type < mjGEOM_SPHERE || type > mjGEOM_MESH) return box;
    // geom_aabb is expressed in the compiled geometry's local frame.
    const double* a = m->geom_aabb+6*id;
    const double* p = d->geom_xpos+3*id;
    const double* r = d->geom_xmat+9*id;
    for (int i=0; i<3; i++) {
        box.center[i] = p[i];
        for (int j=0; j<3; j++) {
            box.center[i] += r[3*i+j]*a[j];
            box.extent[i] += std::abs(r[3*i+j])*a[j+3];
        }
        if (!std::isfinite(box.center[i]) || std::abs(box.center[i]) > 100 ||
            !(box.extent[i]>0 && box.extent[i]<100)) return Bounds{};
    }
    box.valid = true;
    return box;
}

static bool separate(const Bounds& a, const Bounds& b, double horizon) {
    if (!a.valid || !b.valid) return false;
    for (int i=0; i<3; i++)
        if (std::abs(a.center[i]-b.center[i]) >
                a.extent[i]+b.extent[i]+horizon+0.001) return true;
    return false;
}

extern "C" int distances(const mjModel* m, mjData* d, const int* indices,
                         int arms, int pairs, double h, int* found, double* values, int* calls) {
    if (!m || !d || m->ngeom>512 || arms<0 || pairs<arms || h!=.025) return -1;
    mj_kinematics(m,d);
    Bounds all[512];
    for (int i=0; i<m->ngeom; i++) all[i] = bounds(m,d,i);
    int n=0;
    *calls=0;
    for (int k=0; k<pairs; k++) {
        int i=indices[2*k], j=indices[2*k+1];
        if (i<0 || j<0 || i>=m->ngeom || j>=m->ngeom) return -1;
        if (k<arms) {
            const double* a=d->geom_xpos+3*i;
            const double* b=d->geom_xpos+3*j;
            double x=a[0]-b[0], y=a[1]-b[1], z=a[2]-b[2];
            double radius=m->geom_rbound[i]+m->geom_rbound[j]+h;
            // Keep a conservative band for floating point summation differences.
            if (x*x+y*y+z*z > radius*radius+1.e-12) continue;
        }
        if (separate(all[i], all[j], h)) continue;
        ++*calls;
        double v=mj_geomDistance(m,d,i,j,h,nullptr);
        if (v<h) {
            found[n]=k;
            values[n++]=v;
        }
    }
    return n;
}
