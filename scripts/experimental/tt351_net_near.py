"""Opt-in ordinary rally net-clip legality for the isolated near-player predictive kernel."""
from contextlib import contextmanager
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import tt120_native_continuation as cont, tt29_rally_physics as physics
from .tt4_transfer_trial import _hash

DECLARATION='bool table_contact = false, net_crossed = false, fault = false;'
CONTACT='else if (landed && geom != net) { fault = true; break; }'
CERTIFICATE='if (landed && net_crossed && std::isfinite(best) && clearance >= 0.0) {'
RELAXED='if (landed && net_crossed && std::isfinite(best) && (clearance >= 0.0 || net_touched)) {'


def replace_once(s,a,b):
    if s.count(a)!=1:raise ValueError('Native change no longer matches the reviewed site')
    return s.replace(a,b)


def source(continued=False):
    if _hash(cont.CPP)!=cont.REVIEWED or physics.mujoco.__version__!=cont.REVIEWED_MUJOCO:
        raise ValueError('Unreviewed native predictor or MuJoCo ABI')
    s=cont.CPP.read_text()
    s=replace_once(s,DECLARATION,DECLARATION+'\n            bool net_touched = false;')
    s=replace_once(s,CONTACT,'else if (side == 1 && struck && !landed && geom == net) { net_touched = true; }\n'
                   '                        '+CONTACT)
    if continued:
        with patch.object(cont,'FLAGS',cont.FLAGS+['net_touched']):
            s=cont.source(s)
        if any(x not in s for x in ('net_touched = keep.net_touched', 'keep.net_touched = net_touched')):
            raise ValueError('Net handling must be preserved by resumed native model prefixes')
    return replace_once(s,CERTIFICATE,RELAXED)


@lru_cache(maxsize=2)
def kernel(continued=False):
    temp=TemporaryDirectory(prefix='tt351-net-near-')
    path=Path(temp.name);cpp=path/'near.cpp';so=path/'near.so'
    cpp.write_text(source(continued))
    package=Path(physics.mujoco.__file__).parent
    library=next(package.glob('libmujoco.so.*'))
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-fopenmp',
                    '-I',str(package/'include'),str(cpp),str(library),f'-Wl,-rpath,{package}','-o',str(so)],check=True)
    mod=ctypes.CDLL(str(so)); f=mod.trial_strokes_v5
    old,_=physics._native_trials()
    ptr=ctypes.c_void_p
    f.argtypes=(*old.argtypes,ptr,ptr,ptr) if continued else old.argtypes
    f.restype=None
    if not continued:return f,temp
    make,release,count,memory=mod.make_prefix_pool,mod.delete_prefix_pool,mod.count_prefix_data,mod.bytes_prefix_pool
    make.argtypes,make.restype=(ctypes.c_int,),ptr
    release.argtypes,release.restype=(ptr,),None
    count.argtypes,count.restype=(ptr,),ctypes.c_int
    memory.argtypes,memory.restype=(ptr,),ctypes.c_size_t
    return f,make,release,count,memory,temp


def isolated(predictor):
    """Patch only a private model instance, never an arena executing or scoring real play."""
    if predictor.side!=1:raise ValueError('Opt-in is only for the near-player rally predictor')
    return patch.object(predictor,'trial',kernel()[0])


class NearMode:
    def __init__(self,actor):
        self.actor=actor
        self.continuation=None
        if actor.continuation is not None:
            with patch.object(cont,'kernel',lambda:kernel(True)):
                self.continuation=cont.ContinueRollout(actor.engine.predict)

    @contextmanager
    def enabled(self):
        a=self.actor
        with isolated(a.engine.predict),patch.object(a,'continuation',self.continuation):
            yield

    def close(self):
        if self.continuation is not None:self.continuation.close()
