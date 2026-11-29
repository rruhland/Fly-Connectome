#include <cstddef>
#include <cstring>
#include <mujoco/mujoco.h>
#include <mujoco/mjxmacro.h>

// The reviewed MjModel and MjData contain owned buffers and runtime pointers.
// Export byte ranges without exporting pointer identities or copying unused stack.
extern "C" const void* model_range(const mjModel* m, int part, size_t* length) {
    if (part == 0) { *length = m->nbuffer; return m->buffer; }
    if (part == 1) { *length = sizeof(m->opt); return &m->opt; }
    *length = sizeof(m->stat);
    return &m->stat;
}

extern "C" const void* data_range(const mjData* d, int part, size_t* length) {
    if (part == 0) { *length = d->nbuffer; return d->buffer; }
    if (part == 1) { *length = sizeof(d->warning); return &d->warning; }
    *length = offsetof(mjData, buffer) - offsetof(mjData, ncon);
    return &d->ncon;
}

extern "C" int match_range(const void* data, const char* saved, size_t bytes) {
    return bytes == 0 || std::memcmp(data, saved, bytes) == 0;
}

extern "C" int data_supported(const mjData* d) {
    return !d->pstack && !d->pbase && !d->threadpool && !d->threadlock && !d->nplugin;
}

extern "C" int stateless_callbacks() {
    return !mjcb_passive && !mjcb_control && !mjcb_contactfilter && !mjcb_sensor
        && !mjcb_act_dyn && !mjcb_act_gain && !mjcb_act_bias;
    // Built-in mjcb_time only affects the native timer diagnostics (not trial outputs).
}


// Arena alignment gaps may retain bytes from unrelated scratch allocations.
// Compare every allocated named MuJoCo data array, with length/offset and
// the total allocation, without including those indeterminate gaps.
extern "C" size_t arena_key(const mjModel* m, const mjData* d, char* dest, size_t cap) {
    constexpr size_t invalid = static_cast<size_t>(-1);
    size_t size = 0;
    auto write = [&](const void* src, size_t count) {
        if (dest && size <= cap && count <= cap-size) std::memcpy(dest+size,src,count);
        size += count;
    };
    write(&d->narena,sizeof(d->narena));
    write(&d->parena,sizeof(d->parena));
    const bool sparse = mj_isSparse(m);
    auto layout_only = [&](const char* name) {
        // A dense Jacobian never reads the allocated sparse row/column
        // index arrays. Their inactive bytes can come from prior scratch.
        return !sparse && (!std::strcmp(name,"efc_J_rownnz") || !std::strcmp(name,"efc_J_rowadr")
                           || !std::strcmp(name,"efc_J_rowsuper") || !std::strcmp(name,"efc_J_colind"));
    };
    #undef MJ_M
    #undef MJ_D
    #define MJ_M(k) m->k
    #define MJ_D(k) d->k
    #define X(T,k,n,c) { \
        size_t offset = invalid; \
        size_t count = layout_only(#k) ? 0 : (n)*(c)*sizeof(T); \
        if (d->k) { \
            const auto addr = reinterpret_cast<uintptr_t>(d->k); \
            const auto start = reinterpret_cast<uintptr_t>(d->arena); \
            if (addr < start || addr-start > d->parena || count > d->parena-(addr-start)) return invalid; \
            offset = addr-start; \
        } \
        write(&offset,sizeof(offset)); \
        if (count && d->k) write(d->k,count); \
    }
    MJDATA_ARENA_POINTERS
    #undef X
    return size;
}
