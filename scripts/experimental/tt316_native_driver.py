"""Optional same-BLAS implementation of reviewed one-worker far drive."""
from contextlib import contextmanager
import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt29_partner as original

STOCK=original._drive
REVIEWED='eee220b30218edca9dc0b01cd6aab35009b3e37c4ee8c493a5ad4a53c8795588'


@lru_cache(maxsize=1)
def kernel():
    if mujoco.__version__!='3.17.0' or np.__version__ not in ('2.3.5','2.5.4'):
        return None
    if sha256(Path(original.__file__).read_bytes()).hexdigest()!=REVIEWED:
        return None
    if tuple(getattr(original,k) for k in ('MASS','INERTIA','LINEAR_SPEED','LINEAR_ACCELERATION','ANGULAR_SPEED','ANGULAR_ACCELERATION'))!=(.65,.004,3.45,46.,10.,175.):
        return None
    pkg=Path(mujoco.__file__).parent
    np_lib=Path(np.__file__).parent.parent/'numpy.libs'
    work=TemporaryDirectory(prefix='tt316-native-driver-')
    out=Path(work.name)/'far.so'
    try:
        mj=next(pkg.glob('libmujoco.so.*'))
        blas=next(np_lib.glob('libscipy_openblas64_*.so'))
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fno-builtin-pow','-shared','-fPIC',
                        '-I',str(pkg/'include'),str(Path(__file__).with_name('tt316_exact_far_drive.cpp')),
                        str(mj),str(blas),f'-Wl,-rpath,{pkg}',f'-Wl,-rpath,{np_lib}','-o',str(out)],
                       check=True,capture_output=True)
        dl=ctypes.CDLL(str(out))
        p,d=ctypes.c_void_p,ctypes.c_double
        f=dl.far_drive;f.argtypes=(p,p,p,d,d,p,p,p,d,d,p,p);f.restype=ctypes.c_int
    except (OSError,subprocess.SubprocessError,StopIteration):
        work.cleanup()
        return None
    return dl,f,work


class Driver:
    def __init__(self):
        state=kernel()
        self.native=None if state is None else state[1]
        self.stroke=None
        self.prev_home=self.prev_home_quat=None
        self.home=(None,None)
        self.fast_calls=0
        self.fallback_calls=0
        self.target=None

    @staticmethod
    def address(x,shape,write=False):
        if (type(x) is not np.ndarray or x.dtype!=np.float64 or not x.flags.c_contiguous
                or x.shape!=shape or not x.flags.aligned or write and not x.flags.writeable):
            return None
        return x.ctypes.data

    def __call__(self,force,q,v,now,dt,stroke,home,home_quat):
        if self.native is None or (stroke is not None and (type(stroke) is not original.Stroke or now<=stroke.start)):
            self.fallback_calls+=1
            return STOCK(force,q,v,now,dt,stroke,home,home_quat)
        if stroke is None:
            if self.prev_home is not home or self.prev_home_quat is not home_quat:
                self.prev_home,self.prev_home_quat=home,home_quat
                self.home=(self.address(home,(3,)),self.address(home_quat,(4,)))
            if None not in self.home:
                c,x,u,t0,eta,ref,n=None,None,None,0.,0.,*self.home
            else:
                self.fallback_calls+=1
                return STOCK(force,q,v,now,dt,stroke,home,home_quat)
        else:
            if self.stroke is not stroke:
                self.stroke=stroke
                self.target=(self.address(stroke.coefficients,(6,3)),self.address(stroke.center,(3,)),
                             self.address(stroke.velocity,(3,)),self.address(stroke.orientation,(4,)))
            c,x,u,n=self.target
            if None in self.target:
                self.fallback_calls+=1
                return STOCK(force,q,v,now,dt,stroke,home,home_quat)
            t0,eta,ref=stroke.start,stroke.eta,None
        f,qp,vel=self.address(force,(6,),True),self.address(q,(7,)),self.address(v,(6,))
        if None not in (f,qp,vel) and self.native(f,qp,vel,now,dt,c,x,u,t0,eta,ref,n):
            self.fast_calls+=1
            return None
        self.fallback_calls+=1
        return STOCK(force,q,v,now,dt,stroke,home,home_quat)


@contextmanager
def enabled():
    if original._drive is not STOCK:
        raise ValueError('Do not replace a non-stock far drive')
    drive=Driver()
    with patch.object(original,'_drive',drive):
        yield drive
