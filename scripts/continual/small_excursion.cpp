// CL2002. Simulated no-ball calibration and subsequent release. Preserve
// actuator state and the command ring, including every directional change.
#include "field_court.cpp"

extern "C" int calibration_bytes() { return sizeof(Court); }

extern "C" void absent_ball(void* data, int size) {
    auto* bytes = static_cast<unsigned char*>(data);
    for (int i = 0; i < size; ++i) {
        Court a;
        auto* slot = bytes+i*sizeof(Court);
        std::memcpy(&a, slot, sizeof(Court));
        a.alive = false;
        std::memcpy(slot, &a, sizeof(Court));
    }
}

extern "C" void introduce_ball(void* data, int size, double* out) {
    auto* bytes = static_cast<unsigned char*>(data);
    for (int i = 0; i < size; ++i) {
        Court a;
        auto* slot = bytes+i*sizeof(Court);
        std::memcpy(&a, slot, sizeof(Court));
        auto& s = a.cfg.initial;
        s.at = -a.last;
        a.p = s.p;
        a.v = s.v;
        a.spin = a.cfg.spin;
        a.free_z = a.p[2];
        a.alive = true;
        a.ordinal = 0;
        a.hit_time = -1;
        a.observe(out+26*i);
        std::memcpy(slot, &a, sizeof(Court));
    }
}
