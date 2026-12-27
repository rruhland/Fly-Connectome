// CL1718. Stable selection on the reference's float64 costs. The old segment
// precedes the common suffix. Keep equal distances in original receipt order.
#include <cstdint>

extern "C" void nearest(int n, int recent, int limit, const int32_t* ends,
                        const double* cost, int32_t* out) {
    for (int i=0; i<n; ++i) {
        int first = ends[i+1] + recent - limit;
        if (first < ends[i]) first = ends[i];
        int32_t* top = out + i*35;
        for (int j=0; j<35; ++j) top[j]=-1;
        int count = 0;
        for (int part=0; part<2; ++part) {
            const int begin = part ? ends[n] : first;
            const int end = part ? ends[n]+recent : ends[i+1];
            for (int r=begin; r<end; ++r, ++count) {
                for (int c=0; c<7; ++c) {
                    const int k = c ? 5 : 3;
                    const double d = cost[r*7+c];
                    if (count>=k && d>=cost[top[7*(k-1)+c]*7+c]) continue;
                    int pos = count<k ? count : k-1;
                    while (pos && d<cost[top[7*(pos-1)+c]*7+c]) {
                        top[7*pos+c] = top[7*(pos-1)+c];
                        --pos;
                    }
                    top[7*pos+c] = r;
                }
            }
        }
    }
}
