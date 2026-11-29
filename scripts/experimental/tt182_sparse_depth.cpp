// Exact whole-field color census, with native-depth reads only on detector support.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" void glReadPixels(int, int, int, int, unsigned, unsigned, void*);

struct Region {
    int x0, y0, x1, y1;
    Region(int w, int h):x0(w),y0(h),x1(-1),y1(-1){}
    void add(int x, int y) { x0=std::min(x0,x); y0=std::min(y0,y); x1=std::max(x1,x); y1=std::max(y1,y); }
    int area() const { return (x0<=x1 && y0<=y1) ? (x1-x0+1)*(y1-y0+1) : 0; }
};

static bool orange(int r,int g,int b) {
    const int c=r-b,t=100*(g-b);
    return c>=64 && t>25*c && t<62*c && 100*b<24*r;
}

static void copy_actual(int w,const Region& box,const std::uint8_t* colors,float* depth,
                        const std::uint8_t* bg,const float* bg_z,std::uint8_t* out) {
    if (!box.area()) return;
    constexpr unsigned gl_depth_stencil=0x84F9,gl_float_stencil_rev=0x8DAD;
    glReadPixels(box.x0,box.y0,box.x1-box.x0+1,box.y1-box.y0+1,gl_depth_stencil,gl_float_stencil_rev,depth);
    auto j=0;
    for (int y=box.y0;y<=box.y1;++y) for (int x=box.x0;x<=box.x1;++x,++j) {
        const auto i=static_cast<std::size_t>(y)*w+x;
        auto* rgb=out+3*i;
        if (depth[2*j]>bg_z[i]) {
            const auto* p=colors+4*i;
            rgb[0]=p[2]; rgb[1]=p[1]; rgb[2]=p[0];
        } else std::memcpy(rgb,bg+3*i,3);
    }
}

extern "C" int depth_support(int w,int h,std::uint8_t* colors,float* depth,
                   const std::uint8_t* bg,const float* bg_z,const std::uint8_t* bg_mask,
                   std::uint8_t* out,int* areas) noexcept {
    constexpr unsigned gl_bgra=0x80E1,gl_uint_rev=0x8367;
    glReadPixels(0,0,w,h,gl_bgra,gl_uint_rev,colors);
    Region boxes[]={Region(w,h),Region(w,h)};
    const auto n=static_cast<std::size_t>(w)*h;
    for (int y=0;y<h;++y) for (int j=0;j<2;++j) {
        auto i=static_cast<std::size_t>(y)*w+j*(w/2);
        for(int x=j*(w/2);x<(j+1)*(w/2);++x,++i) {
            const auto* p=colors+4*i;
            if (bg_mask[i] || orange(p[2],p[1],p[0])) boxes[j].add(x,y);
        }
    }
    areas[0]=boxes[0].area();areas[1]=boxes[1].area();
    if (4*static_cast<std::size_t>(areas[0]+areas[1])>=n) {
        Region full(w,h);full.add(0,0);full.add(w-1,h-1);
        copy_actual(w,full,colors,depth,bg,bg_z,out);
        return 1;
    }
    std::memset(out,0,3*n);  // known non-orange outside the two full-field support regions
    for (const auto& bbox:boxes) copy_actual(w,bbox,colors,depth,bg,bg_z,out);
    return 0;
}
