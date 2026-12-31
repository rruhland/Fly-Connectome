// CL2079. Minimal array interface to the standalone simulation header.
#include "wrist_clock79.hpp"
#include <cstring>
#include <new>

using namespace wrist79;
namespace {
Body read_law(const double* parameters) {
    Body law{};
    std::memcpy(&law, parameters, sizeof(Body));
    return law;
}
Pitch read_request(const double* data) {
    return {data[0], data[1], data[2]};
}
}

extern "C" Clock* w79_new() { return new Clock{}; }
extern "C" void w79_free(Clock* s) { delete s; }
extern "C" int w79_step(Clock* s, const double* p, const double* u, double dt, double* out) {
    try {
        const auto q = s->step(read_law(p), read_request(u), dt);
        std::copy(q.begin(), q.end(), out);
        const auto v = s->velocity();
        std::copy(v.begin(), v.end(), out + 3);
        return 0;
    } catch (const std::invalid_argument&) { return -1; }
}

// Rows are reset, seconds before acknowledgement, seconds until next read
// after acknowledgement, and three absolute target offsets.
extern "C" int w79_run(const double* parameters, const double* rows, int n, double* out) {
    const Body law = read_law(parameters);
    Clock s;
    Pitch held{};
    try {
        for (int i = 0; i < n; i++, rows += 6, out += 3) {
            if (rows[0]) { s = Clock{}; held = Pitch{}; }
            if (rows[1] > 0) s.step(law, held, rows[1]);
            held = read_request(rows + 3);
            const Pitch q = s.step(law, held, rows[2]);
            std::copy(q.begin(), q.end(), out);
        }
        return 0;
    } catch (const std::invalid_argument&) { return -1; }
}
