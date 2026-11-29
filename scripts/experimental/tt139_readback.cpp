#include <cstdint>
#include <cstddef>
#include <cstring>

extern "C" {
void glReadPixels(int, int, int, int, unsigned, unsigned, void*);
void glGenBuffers(int, unsigned*);
void glDeleteBuffers(int, const unsigned*);
void glBindBuffer(unsigned, unsigned);
void glBufferData(unsigned, std::ptrdiff_t, const void*, unsigned);
void* glMapBufferRange(unsigned, std::ptrdiff_t, std::ptrdiff_t, unsigned);
unsigned char glUnmapBuffer(unsigned);
void glGetIntegerv(unsigned, int*);
void glGenFramebuffers(int,unsigned*);
void glDeleteFramebuffers(int,const unsigned*);
void glBindFramebuffer(unsigned,unsigned);
void glGenRenderbuffers(int,unsigned*);
void glDeleteRenderbuffers(int,const unsigned*);
void glBindRenderbuffer(unsigned,unsigned);
void glRenderbufferStorage(unsigned,unsigned,int,int);
void glFramebufferRenderbuffer(unsigned,unsigned,unsigned,unsigned);
unsigned glCheckFramebufferStatus(unsigned);
void glBlitFramebuffer(int,int,int,int,int,int,int,int,unsigned,unsigned);
unsigned char glIsEnabled(unsigned);
void glDisable(unsigned);
void glEnable(unsigned);
}

namespace {
constexpr unsigned pack_buffer=0x88EB, pack_binding=0x88ED, stream_read=0x88E1;
constexpr unsigned rgba_bgra=0x80E1, uint_rev=0x8367, map_read=0x0001;
constexpr unsigned read_fbo=0x8CA8, draw_fbo=0x8CA9, rb=0x8D41;
constexpr unsigned read_binding=0x8CAA, draw_binding=0x8CA6, rb_binding=0x8CA7;
constexpr unsigned rgba8=0x8058, attachment=0x8CE0, complete=0x8CD5;
constexpr unsigned color=0x00004000, nearest=0x2600;
constexpr unsigned scissor=0x0C11;
}

extern "C" unsigned start_pair(int w,int h) noexcept {
    unsigned p=0;
    int old=0;
    glGetIntegerv(pack_binding,&old);
    glGenBuffers(1,&p);
    glBindBuffer(pack_buffer,p);
    glBufferData(pack_buffer,2*4*static_cast<std::ptrdiff_t>(w)*h,nullptr,stream_read);
    glBindBuffer(pack_buffer,old);
    return p;
}

extern "C" void enqueue_eye(unsigned p,int w,int h,int side) noexcept {
    int old=0;
    glGetIntegerv(pack_binding,&old);
    glBindBuffer(pack_buffer,p);
    glReadPixels(0,0,w,h,rgba_bgra,uint_rev,reinterpret_cast<void*>(static_cast<std::intptr_t>(side)*w*h*4));
    glBindBuffer(pack_buffer,old);
}

extern "C" bool pixels_pair(unsigned p,int w,int h,std::uint8_t* out) noexcept {
    int old=0;
    glGetIntegerv(pack_binding,&old);
    glBindBuffer(pack_buffer,p);
    const std::size_t n=static_cast<std::size_t>(w)*h*8;
    const void* src=glMapBufferRange(pack_buffer,0,n,map_read);
    bool valid=false;
    if (src != nullptr) {
        std::memcpy(out,src,n);
        valid=glUnmapBuffer(pack_buffer);
    }
    glBindBuffer(pack_buffer,old);
    return valid;
}

extern "C" void pixels_bgra(int w,int h,std::uint8_t* out) noexcept {
    glReadPixels(0,0,w,h,rgba_bgra,uint_rev,out);
}

extern "C" void close_pair(unsigned n) noexcept { glDeleteBuffers(1,&n); }

extern "C" bool create_stage(int w,int h,unsigned* pair) noexcept {
    int olddraw=0,oldrb=0;
    glGetIntegerv(draw_binding,&olddraw);
    glGetIntegerv(rb_binding,&oldrb);
    glGenFramebuffers(1,pair);
    glGenRenderbuffers(1,pair+1);
    glBindFramebuffer(draw_fbo,pair[0]);
    glBindRenderbuffer(rb,pair[1]);
    glRenderbufferStorage(rb,rgba8,2*w,h);
    glFramebufferRenderbuffer(draw_fbo,attachment,rb,pair[1]);
    const bool ok=glCheckFramebufferStatus(draw_fbo)==complete;
    glBindRenderbuffer(rb,oldrb);
    glBindFramebuffer(draw_fbo,olddraw);
    return ok;
}

extern "C" void stage_eye(unsigned source,unsigned stage,int w,int h,int side) noexcept {
    int oldread=0,olddraw=0;
    glGetIntegerv(read_binding,&oldread);
    glGetIntegerv(draw_binding,&olddraw);
    glBindFramebuffer(read_fbo,source);
    glBindFramebuffer(draw_fbo,stage);
    const bool had_scissor = glIsEnabled(scissor);
    if (had_scissor) glDisable(scissor);
    // Exact multisampling resolve at the original local pixel coordinates.
    // Move the already rasterized pixels, not the actual viewport.
    glBlitFramebuffer(0,0,w,h,side*w,0,(side+1)*w,h,color,nearest);
    if (had_scissor) glEnable(scissor);
    glBindFramebuffer(read_fbo,oldread);
    glBindFramebuffer(draw_fbo,olddraw);
}

extern "C" void get_stage(unsigned stage,int w,int h,std::uint8_t* out) noexcept {
    int old=0;
    glGetIntegerv(read_binding,&old);
    glBindFramebuffer(read_fbo,stage);
    glReadPixels(0,0,2*w,h,rgba_bgra,uint_rev,out);
    glBindFramebuffer(read_fbo,old);
}

extern "C" void close_stage(const unsigned* pair) noexcept {
    glDeleteFramebuffers(1,pair);
    glDeleteRenderbuffers(1,pair+1);
}
