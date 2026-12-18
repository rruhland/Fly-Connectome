// CPU components for centered, rectified 640 x 480 RGB. No global frame state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>

using byte = uint8_t;
using Seed = std::array<double,4>;

static void opening(std::vector<byte>& a,int w,int h) {
    std::vector<byte> b(a.size());
    for (int pass=0;pass<6;++pass) {
        for (int y=0;y<h;++y) {
            for (int x=0;x<w;++x) {
                int i=y*w+x;
                if (pass<3)
                    b[i]=a[i] && x && y && x+1<w && y+1<h &&
                         a[i-1] && a[i+1] && a[i-w] && a[i+w];
                else
                    b[i]=a[i] || (x && a[i-1]) || (x+1<w && a[i+1]) ||
                         (y && a[i-w]) || (y+1<h && a[i+w]);
            }
        }
        a.swap(b);
    }
}

extern "C" int components(const byte* rgb,int edge,double* result) {
    const int s=edge ? 2 : 1, w=640/s, h=480/s;
    std::vector<byte> mask(w*h);
    for (int y=0;y<h;++y) {
        for (int x=0;x<w;++x) {
            const byte* p=rgb+3*s*(640*y+x);
            int low=std::min({p[0],p[1],p[2]}),high=std::max({p[0],p[1],p[2]});
            mask[y*w+x]=edge ? (low>182 && high-low<23) : (p[0]>=72 && high-low<=6);
        }
    }
    if (edge) opening(mask,w,h);
    // Merge adjacent foreground runs instead of visiting eight neighbors per pixel.
    struct Region {
        int parent,xmin,ymin,xmax,ymax,red,sx,sy,count;
    };
    struct Run { int left,right,id; };
    std::vector<Region> nodes;
    std::vector<Run> prev,current;
    auto root=[&](int k) {
        while (nodes[k].parent!=k) {
            nodes[k].parent=nodes[nodes[k].parent].parent;
            k=nodes[k].parent;
        }
        return k;
    };
    for (int y=0;y<h;++y) {
        current.clear();
        size_t j=0;
        const int padding=edge ? 0 : 1;
        for (int x=0;x<w;) {
            if (!mask[y*w+x]) { ++x; continue; }
            int left=x,red=0;
            while (x<w && mask[y*w+x]) {
                if (!edge) red=std::max(red,int(rgb[3*(y*w+x)]));
                ++x;
            }
            int right=x-1,id=int(nodes.size());
            nodes.push_back({id,left,y,right,y,red,(left+right)*(x-left)/2,y*(x-left),x-left});
            while (j<prev.size() && prev[j].right<left-padding) ++j;
            for (size_t i=j;i<prev.size() && prev[i].left<=right+padding;++i) {
                int k=root(prev[i].id);
                if (k==id) continue;
                if (k<id) std::swap(k,id);
                nodes[k].parent=id;
                auto& a=nodes[id];
                auto& b=nodes[k];
                a.xmin=std::min(a.xmin,b.xmin); a.xmax=std::max(a.xmax,b.xmax);
                a.ymax=std::max(a.ymax,b.ymax); a.red=std::max(a.red,b.red);
                a.sx+=b.sx; a.sy+=b.sy; a.count+=b.count;
            }
            current.push_back({left,right,id});
        }
        current.swap(prev);
    }
    std::vector<Seed> seeds;
    double best=0.;
    for (int i=0;i<int(nodes.size());++i) {
        const auto& [parent,xmin,ymin,xmax,ymax,red,sx,sy,count]=nodes[i];
        if (parent!=i) continue;
        double size=std::max(xmax-xmin,ymax-ymin)+1,area=count;
        double x=s*(xmin+(sx-area*xmin)/area),y=s*(ymin+(sy-area*ymin)/area);
        if (edge) {
            if (size>=7 && size<=90 && area>=.29*(size*size)) seeds.push_back({area,x,y,size});
        } else {
            if (area<12 || !xmin || !ymin || xmax==w-1 || ymax==h-1 || size>160 || red<150) continue;
            double compact=area/(size*size);
            if (compact<.48) continue;
            double radius=std::sqrt(area/3.14159265358979323846);
            double score=std::min(radius,9.)+3.*compact;
            if (score>best) {
                best=score;
                seeds.assign(1,Seed{area,x,y,radius});
            }
        }
    }
    if (edge) std::stable_sort(seeds.begin(),seeds.end(),[](auto a,auto b){return a[0]>b[0];});
    int count=std::min(5,int(seeds.size()));
    for (int i=0;i<count;++i) std::copy_n(seeds[i].begin(),4,result+4*i);
    return count;
}

extern "C" int strongest(const byte* rgb,const double* rays,double x,double y,
                         double radius,double band,double* points) {
    int count=0;
    for (int k=0;k<64;++k) {
        int best=45*45;
        const double* found=nullptr;
        for (int i=2;i<=88;++i) {
            if (std::abs(i-radius)>=band) continue;
            auto p=rays+2*(89*k+i-1);
            auto sample=[&](int offset) {
                int u=std::clamp(int(std::nearbyint(x+p[offset])),0,639);
                int v=std::clamp(int(std::nearbyint(y+p[offset+1])),0,479);
                return rgb+3*(640*v+u);
            };
            auto a=sample(-2),b=sample(2);
            int r=a[0]-b[0],g=a[1]-b[1],blue=a[2]-b[2];
            int score=r*r+g*g+blue*blue;
            if (score>best) { best=score; found=p; }
        }
        if (found) {
            points[count*2]=std::nearbyint(x+found[0]);
            points[count*2+1]=std::nearbyint(y+found[1]);
            ++count;
        }
    }
    return count;
}
