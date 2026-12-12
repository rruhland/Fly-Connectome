// Independent replay only. Reuse the conservative local bounds from TT29.
#include "tt29_rally_rollout.cpp"

extern "C" int court_pairs(const mjModel* m, mjData* d, const int* pairs, int count,
                           double horizon, int* ids, double* distances) {
    mj_kinematics(m, d);
    std::vector<WorldBox> boxes(m->ngeom);
    for (int i=0; i<m->ngeom; ++i) {
        auto local = local_clearance_box(m,i);
        if (local.finite) boxes[i] = world_clearance_box(d,i,local);
        else boxes[i].finite = false;
    }
    int n = 0;
    for (int j=0; j<count; ++j) {
        const int a = pairs[2*j], b = pairs[2*j+1];
        if (a<0 || b<0 || a>=m->ngeom || b>=m->ngeom) return -1;
        if (boxes_separated(boxes[a],boxes[b],horizon)) continue;
        const double gap = mj_geomDistance(m,d,a,b,horizon,nullptr);
        if (!std::isfinite(gap)) return -1;
        if (gap<horizon) {
            ids[n] = j;
            distances[n++] = gap;
        }
    }
    return n;
}
