#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstddef>
#include <mujoco/mujoco.h>

extern "C" {
void glEnable(unsigned); void glDisable(unsigned); unsigned char glIsEnabled(unsigned);
void glStencilMask(unsigned); void glClearStencil(int); void glClear(unsigned);
void glScissor(int,int,int,int); void glStencilFunc(unsigned,int,unsigned);
void glStencilOp(unsigned,unsigned,unsigned);
void glReadPixels(int,int,int,int,unsigned,unsigned,void*);
}

static bool in_roi(const mjvGLCamera& cam,const float* pos,double radius,
                   const int* box,int eye,int width,int height) {
    if(cam.orthographic || cam.frustum_near<=0.)return true;
    const double vx=pos[0]-cam.pos[0],vy=pos[1]-cam.pos[1],vz=pos[2]-cam.pos[2];
    const double d=vx*cam.forward[0]+vy*cam.forward[1]+vz*cam.forward[2];
    if(d<2*radius)return true;
    const double u=vx*cam.up[0]+vy*cam.up[1]+vz*cam.up[2];
    const double h=vx*(cam.forward[1]*cam.up[2]-cam.forward[2]*cam.up[1])+
                   vy*(cam.forward[2]*cam.up[0]-cam.forward[0]*cam.up[2])+
                   vz*(cam.forward[0]*cam.up[1]-cam.forward[1]*cam.up[0]);
    const double half=cam.frustum_width ? cam.frustum_width :
        .5*width/height*(cam.frustum_top-cam.frustum_bottom);
    const double left=cam.frustum_center-half,span=2*half;
    // Four original raster pixels of extra guard, not an altered projection.
    const double xmin=(left+(box[0]-eye*width-4.)/width*span)/cam.frustum_near;
    const double xmax=(left+(box[0]-eye*width+box[2]+4.)/width*span)/cam.frustum_near;
    const double ymin=(cam.frustum_bottom+(box[1]-4.)/height*(cam.frustum_top-cam.frustum_bottom))/cam.frustum_near;
    const double ymax=(cam.frustum_bottom+(box[1]+box[3]+4.)/height*(cam.frustum_top-cam.frustum_bottom))/cam.frustum_near;
    return !(h>xmax*d+radius*std::hypot(1.,xmax) || h<xmin*d-radius*std::hypot(1.,xmin)
             || u>ymax*d+radius*std::hypot(1.,ymax) || u<ymin*d-radius*std::hypot(1.,ymin));
}

extern "C" int roi_cull(float* first_pos,const float* left_pos,const float* right_pos,
    int n,int first_type,int first_id,const int* boxes,int width,int height,const mjModel* model) {
    auto* geoms=reinterpret_cast<mjvGeom*>(reinterpret_cast<char*>(first_pos)-offsetof(mjvGeom,pos));
    const auto* left=reinterpret_cast<const mjvGLCamera*>(reinterpret_cast<const char*>(left_pos)-offsetof(mjvGLCamera,pos));
    const auto* right=reinterpret_cast<const mjvGLCamera*>(reinterpret_cast<const char*>(right_pos)-offsetof(mjvGLCamera,pos));
    if(n<=0 || geoms[0].type!=first_type || geoms[0].objid!=first_id)return 0;
    int kept=0;
    for(int j=0;j<n;++j) {
        const mjvGeom& g=geoms[j];bool keep=true;
        // Retain unbounded, transparent, labelled and reflective geometry.
        // Shadows/reflections are disabled in the unchanged preview raster.
        if(g.objtype==mjOBJ_GEOM && g.objid>=0 && g.objid<model->ngeom &&
           g.type!=mjGEOM_PLANE && g.type!=mjGEOM_HFIELD && g.rgba[3]>=.995f &&
           g.reflectance==0 && g.label[0]==0) {
            const double r=model->geom_rbound[g.objid];
            if(std::isfinite(r) && r>0.) {
                const double radius=1.11*r+.012;
                keep=in_roi(*left,g.pos,radius,boxes,0,width,height) ||
                     in_roi(*right,g.pos,radius,boxes+4,1,width,height);
            }
        }
        if(keep){if(kept!=j)geoms[kept]=g;++kept;}
    }
    return n-kept;
}

// Keep the original full viewport/projection. This clips fragments, not camera
// coordinates or triangles; no native object coordinate enters the ROI.
extern "C" void roi_begin(const int* boxes) {
    constexpr unsigned stencil=0x0B90, scissor=0x0C11, stencil_bit=0x400;
    glDisable(scissor); glStencilMask(0xff); glClearStencil(0); glClear(stencil_bit);
    glEnable(scissor); glClearStencil(1);
    for (int eye=0;eye<2;++eye) {
        const int* b=boxes+4*eye;
        glScissor(b[0],b[1],b[2],b[3]); glClear(stencil_bit);
    }
    glDisable(scissor); glEnable(stencil);
    glStencilFunc(0x0202,1,0xff); // GL_EQUAL
    glStencilOp(0x1E00,0x1E00,0x1E00); // GL_KEEP
    glStencilMask(0);
}

extern "C" int roi_end() {
    const int active=glIsEnabled(0x0B90);
    glDisable(0x0B90); glDisable(0x0C11); glStencilMask(0xff);
    return active;
}

// Copy exactly the original BGRA/depth composite inside each requested ROI.
// Outside pixels are deliberately masked: this is a partial-image sensor.
extern "C" void roi_read(int fullwidth,int height,int capacity,const int* boxes,
    std::uint8_t* color,float* depth,const std::uint8_t* background,
    const float* backdrop,std::uint8_t* result) {
    std::memset(result,0,3*static_cast<std::size_t>(fullwidth)*height);
    for (int eye=0;eye<2;++eye) {
        const int* b=boxes+4*eye;
        auto* rgb=color+4*capacity*eye; auto* z=depth+2*capacity*eye;
        glReadPixels(b[0],b[1],b[2],b[3],0x80E1,0x8367,rgb);
        glReadPixels(b[0],b[1],b[2],b[3],0x84F9,0x8DAD,z);
        for(int j=0;j<b[3];++j) for(int i=0;i<b[2];++i) {
            const int local=j*b[2]+i,global=(b[1]+j)*fullwidth+b[0]+i;
            if(z[2*local]>backdrop[global]) {
                result[3*global]=rgb[4*local+2]; result[3*global+1]=rgb[4*local+1];
                result[3*global+2]=rgb[4*local];
            } else {
                std::memcpy(result+3*global,background+3*global,3);
            }
        }
    }
}
