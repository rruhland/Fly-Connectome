"""CL441. Use the original optical estimator with compiled component searches."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from .drop_silhouette import RAYS,STEPS

_GRID = np.ascontiguousarray(RAYS[:,None,:]*STEPS[None,:,None])


@lru_cache(maxsize=1)
def detector():
    with TemporaryDirectory(prefix='drop-components-') as folder:
        lib = Path(folder)/'fast.so'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                        str(Path(__file__).with_suffix('.cpp')),'-o',str(lib)],check=True)
        dll = ctypes.CDLL(str(lib))
    ptr = ctypes.c_void_p
    dll.components.argtypes = [ptr,ctypes.c_int,ptr]
    dll.strongest.argtypes = [ptr,ptr,*([ctypes.c_double]*4),ptr]
    return dll


def white(rgb):
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
        raise ValueError('Expected 640 by 480 uint8 RGB')
    rgb = np.ascontiguousarray(rgb)
    dll = detector()
    seeds = np.empty((5,4))
    buf = rgb.ctypes.data
    if dll.components(buf,0,seeds.ctypes.data):
        a,x,y,r = seeds[0]
        return SimpleNamespace(center=np.array([x,y]),radius=float(r),clipped=False,area=int(a))
    n = dll.components(buf,1,seeds.ctypes.data)
    points = np.empty((64,2))
    best,score = None,0
    for _,x,y,radius in seeds[:n]:
        center = np.array([x,y])
        for factor in (.72,.45,.25,.16):
            count = dll.strongest(buf,_GRID.ctypes.data,*center,radius,max(4.,factor*radius),
                                  points.ctypes.data)
            if count<24:
                break
            pts = points[:count]
            d = pts-center
            fit = np.linalg.lstsq(np.c_[2*d,np.ones(len(pts))],(d*d).sum(1),rcond=None)[0]
            center = center+fit[:2]
            radius = np.sqrt(max(0.,fit[2]+fit[:2]@fit[:2]))
        else:
            if not (6<=radius<=82 and np.all(center>radius) and np.all(center+radius<[639,479])):
                continue
            support = int((abs(np.linalg.norm(pts-center,axis=1)-radius)<max(2.,.075*radius)).sum())
            if support>=32 and support>score:
                best = SimpleNamespace(center=center,radius=radius)
                score = support
    return best


def read(cameras,frames):
    from scripts.experimental.tt1061_wrist_bounce import hybrid,monocular,_sight
    a,b = (_sight(v) or white(v) for v in frames)
    p = hybrid(*cameras,a,b)
    if p is not None:
        return p,'both'
    if a is not None:
        return monocular(cameras[0],a),'outside'
    if b is not None:
        return monocular(cameras[1],b),'wrist'
    return None,'missing'
