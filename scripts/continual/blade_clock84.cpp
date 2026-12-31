// CL2084. Compiled with an in-memory copy of the pinned, measured pitch
// replay. Its impact and scoring clock are unchanged. No live inputs.
#include "blade_clock84.hpp"
#include <exception>
#include <algorithm>

extern "C" int b84_motion(int kind, const double* speed, const double* dt, int n, double* out) {
    if (kind < 0 || kind >= 6 || n < 1) return -1;
    blade84::Clock clock;
    try {
        for (int j=0; j<n; ++j, out+=4) {
            const auto m = clock.advance(blade84::models[kind], speed[j], dt[j]);
            out[0] = m.normal;
            out[1] = m.along;
            out[2] = m.angle;
            out[3] = m.attached;
        }
    } catch (const std::exception&) { return -1; }
    return 0;
}

#ifdef CL2084_MIRROR
extern "C" int b84_mirror(void* raw, const double* u, int n, int len, double* out, int kind) {
    if (kind < -1 || kind >= 6) return -1;
    try {
        observed84(raw, u, n, len, out, kind);
    } catch (const std::exception&) { return -1; }
    return 0;
}
#endif
