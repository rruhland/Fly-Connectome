"""Exact per-step parity check for an accelerated full-court clearance reader."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
import ctypes
import subprocess
import sys
import mujoco
import numpy as np

from . import tt783_cross_roster as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,P,S,W = X.T,X.P,X.S,X.C.R.W.W
ROOT = Path('artifacts/tt784_clearance')
PLAN = ROOT/'protocol.json'
CPP = Path(__file__).with_name('tt784_court_pairs.cpp')


@lru_cache(maxsize=1)
def compiled():
    package = Path(mujoco.__file__).parent
    library = next(package.glob('libmujoco.so.*'))
    with TemporaryDirectory(prefix='tt784-') as tmp:
        out = Path(tmp)/'pairs.so'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-I',
                        str(package/'include'),str(CPP),str(library),f'-Wl,-rpath,{package}','-o',str(out)],check=True)
        f = ctypes.CDLL(str(out)).court_pairs
        ptr = ctypes.c_void_p
        f.argtypes = [ptr,ptr,ptr,ctypes.c_int,ctypes.c_double,ptr,ptr]
        f.restype = ctypes.c_int
        return f


class Reader:
    def __init__(self,cad,compare=False):
        self.model = cad.model
        self.tolerance = cad.tolerance
        self.cad,self.compare = cad,compare
        self.samples = self.matches = 0
        self.t_ref = self.t_fast = 0.
        arm = list(zip(cad.arm.first,cad.arm.second,strict=True))
        far = [(g,k) for g in cad.moving for k in cad.surfaces]
        self.labels = [(cad.arm.labels[i],cad.arm.labels[j]) for i,j in arm]
        self.labels.extend((self.model.geom(i).name,self.model.geom(j).name) for i,j in far)
        self.pairs = np.array(arm+far,dtype=np.int32)
        self.ids = np.empty(len(self.pairs),np.int32)
        self.gap = np.empty(len(self.pairs),np.float64)
        self.kernel = compiled()
        self.shadow = mujoco.MjData(self.model)

    def distances(self,shadow,*,horizon):
        self.samples += 1
        start = process_time()
        self.shadow.qpos[:] = shadow.qpos
        n = self.kernel(self.model._address,self.shadow._address,self.pairs.ctypes.data,len(self.pairs),
                        horizon,self.ids.ctypes.data,self.gap.ctypes.data)
        if not 0<=n<=len(self.pairs):
            raise RuntimeError('invalid clearance result')
        fast = [(*self.labels[self.ids[i]],float(self.gap[i])) for i in range(n)]
        if self.compare:
            self.t_fast += process_time()-start
            start = process_time()
            ref = list(self.cad.distances(shadow,horizon=horizon))
            self.t_ref += process_time()-start
            if fast!=ref:
                raise ValueError((self.samples,fast,ref))
            self.matches += 1
        return fast


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = X.path('transfer',9)
    files = [Path(__file__),CPP,CPP.with_name('tt29_rally_rollout.cpp'),Path(W.__file__),
             CPP.with_name('tt37_opponent_audit.py'),CPP.with_name('tt29_arm_clearance.py'),
             X.PLAN,X.ROOT/'first.json',src,Path(_read(src)['origin'])]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Compare original full CAD reader with a C++ broad phase over identical pair '
        'lists. Expand TT29 local boxes with conservative roundoff pads. Retain all unknown '
        'geometries. Same MuJoCo mj_geomDistance and same 25 mm horizon. Reissue every signed '
        'command of TT783 transfer game 9, including restart after an opponent miss. Compare '
        'all names and distances exactly at each physical sample and terminal, then all '
        'commands, placements and event hashes. No live changes.',
        gate='Use accelerated reader only after exact match on all samples, no penetrations '
        'and >=2x measured clearance time reduction. Use original otherwise.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def replay(g,compare):
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    proofs = []
    with (S.C.speed.fast_court(),W.court(ready) as (court,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.A.DRAW)):
        court.max_steps = 1000000
        reader = Reader(cad,compare)
        paid = 0
        for pt in g['points']:
            v = W.replay_point(court,reader,pt,'transfer')
            paid = W.validate_record(v,pt,paid)['closing']
            for k in ('actions','events','placements'):
                assert v[k+'_sha256']==digest_json(pt[k])
            assert v['clearance']['clear'] and not v['clearance']['penetration_samples']
            proofs.append(v)
    assert paid==g['returns'] and g['complete']
    assert reader.samples==sum(v['clearance']['native_steps_and_final'] for v in proofs)
    return reader,proofs


def run():
    check()
    start = process_time()
    g = X.origin(_read(X.path('transfer',9)))
    reader,proofs = replay(g,True)
    ratio = reader.t_ref/reader.t_fast
    assert reader.matches==reader.samples
    z = dict(protocol=_hash(PLAN),samples=reader.samples,matched=reader.matches,pairs=len(reader.pairs),
             ordinary=reader.t_ref,compiled=reader.t_fast,speedup=ratio,cpu=process_time()-start,
             version=mujoco.__version__,advance=ratio>=2.)
    print(z)
    _write(ROOT/'summary.json',dict(z,proofs=proofs))


if __name__=='__main__':
    with P.M.context(),P.C.context(),X.context():
        {'design':design,'run':run}[sys.argv[1]]()
