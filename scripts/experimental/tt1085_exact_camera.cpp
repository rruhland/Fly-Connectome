#include <cstdint>

extern "C" {
void glBindFramebuffer(unsigned target, unsigned framebuffer);
void glBlitFramebuffer(int, int, int, int, int, int, int, int, unsigned, unsigned);
void glGetIntegerv(unsigned parameter, int *value);
void glReadPixels(int, int, int, int, unsigned, unsigned, void *);
}

extern "C" void packed_rgb(int width, int height, int eyes, unsigned source,
                           unsigned resolve, std::uint8_t *packed, std::uint8_t *output) {
    constexpr unsigned read_framebuffer = 0x8CA8;
    constexpr unsigned draw_framebuffer = 0x8CA9;
    constexpr unsigned read_binding = 0x8CAA;
    constexpr unsigned draw_binding = 0x8CA6;
    constexpr unsigned color = 0x4000;
    constexpr unsigned nearest = 0x2600;
    constexpr unsigned bgra = 0x80E1;
    constexpr unsigned reversed_8888 = 0x8367;
    const int columns = width * eyes;
    int read = 0, draw = 0;
    glGetIntegerv(read_binding, &read);
    glGetIntegerv(draw_binding, &draw);
    glBindFramebuffer(read_framebuffer, source);
    if (resolve) {
        glBindFramebuffer(draw_framebuffer, resolve);
        glBlitFramebuffer(0, 0, columns, height, 0, 0, columns, height, color, nearest);
        glBindFramebuffer(read_framebuffer, resolve);
        glBindFramebuffer(draw_framebuffer, draw);
    }
    glReadPixels(0, 0, columns, height, bgra, reversed_8888, packed);
    glBindFramebuffer(read_framebuffer, read);

    for (int eye = 0; eye < eyes; ++eye) {
        for (int y = 0; y < height; ++y) {
            const auto *src = packed + 4 * ((height - 1 - y) * columns + eye * width);
            auto *dst = output + 3 * ((eye * height + y) * width);
            for (int x = 0; x < width; ++x) {
                dst[3*x] = src[4*x + 2];
                dst[3*x + 1] = src[4*x + 1];
                dst[3*x + 2] = src[4*x];
            }
        }
    }
}
