"""Training-only shared MuJoCo swing across many translated post-cue flights."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time

import mujoco
import numpy as np

from . import tt1020_referee_cache as F, tt1036_bounded_teacher as B
from .tt4_transfer_trial import _hash,_read,_write

N = F.H.C.L.F.native
ROOT = Path('artifacts/tt1040_shared_swing')
CPP = Path(__file__).with_suffix('.cpp')
PLAN = ROOT/'protocol.json'
AUDIT = ROOT/'audit.npz'


@lru_cache(maxsize=1)
def compiled():
    package = Path(mujoco.__file__).parent
    library = next(package.glob('libmujoco.so.*'))
    with TemporaryDirectory(prefix='tt1040-') as tmp:
        out=Path(tmp)/'swing.so'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',
                        '-I',str(package/'include'),str(CPP),str(library),f'-Wl,-rpath,{package}','-o',str(out)],
                       check=True)
        f=ctypes.CDLL(str(out)).swing
        p,d,i=ctypes.c_void_p,ctypes.c_double,ctypes.c_int
        f.argtypes=[p]*9+[d,d,d,i,p,p,i,p,i,ctypes.c_bool,p]
        f.restype=None
        return f


def measure(env, args, drives, xy):
    """Approximate. For training only. Rerun chosen actions with TT951."""
    s=env.engine.predict
    a=s.arena
    drives=F._drive_batch(drives)
    xy=np.ascontiguousarray(xy,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all() or np.max(abs(xy))>.12:
        raise ValueError('Expected nonempty array of bounded horizontal shifts in metres')
    gain,q,prev,ref,stride=args
    setup=np.r_[q[:5],prev[:5],ref[:5],stride[:5],gain.ravel()].astype(float)
    assert setup.shape==(95,) and np.isfinite(setup).all()
    assert np.array_equal(a.joints,q)
    assert s.model.nu==11 and len(s.axes)==6 and len(s.other)==len(s.other_home)==5
    assert a.velocity_guard and a.motor_envelope and a.rate_scale==.8 and s.side==1
    assert s.micro==8 and np.array_equal(s.model.geom_size[s.ids[1],:2],[.076,.006])
    ints=(s.axes,s.other,s.ids)
    floats=(s.other_home,a._joint_low,a._joint_high,a._joint_increments)
    assert all(x.dtype==np.intc and x.flags.c_contiguous for x in ints)
    assert all(x.dtype==np.float64 and x.flags.c_contiguous for x in floats)
    y=np.empty((len(drives),len(xy),7))
    compiled()(s.model._address,a.data._address,*(x.ctypes.data for x in ints+floats),
          N.DRAG,N.LIFT,N.NOMINAL_NO_LOAD,s.micro,setup.ctypes.data,
          drives.ctypes.data,len(drives),xy.ctypes.data,len(xy),a._received_bounce,y.ctypes.data)
    return y


def reference(env,args,drives,xy):
    a=env.engine.predict.arena
    p=a.ball.copy()
    try:
        a.ball[:2]+=xy
        return B.T.measure(env.engine.predict,args,drives)
    finally:
        a.ball[:]=p


def anchors():
    with np.load(F.F.FIXTURE) as f:
        prior=f['prior']
    repairs={r['i']:r['history'][-1]['drive'] for r in _read(B.ROWS)['rows'] if r['solved']}
    return [np.array([d,repairs[i]]) if i in repairs else d[None] for i,d in enumerate(prior)]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files=[Path(__file__),CPP,Path(F.__file__),F.F.PLAN,F.F.TEST,F.F.FIXTURE,Path(B.T.__file__),B.ROWS,
           Path(F.H.C.__file__),F.H.C.L.F.CPP]
    _write(PLAN,dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files},
        method='Use every archived unusual TT969 approach (53) and the 11 TT1036 successful '
        'teacher changes. Translate x and y in the training arena only. Compare the first '
        '5 shifts with full TT951 at all 64 drives, including unshifted, diagonal and '
        'axial offsets. Screen 81 shifts total. Horizontal translation on the flat table '
        'preserves free flight before a strike, including spin and drag. Restore coupled '
        'MuJoCo at first possible sphere-cylinder contact. Approximate after separation '
        'using aerodynamics without net interaction or post-separation CAD or speed checks. '
        'This is a training proposal generator, never a player, official scorer or fresh '
        'test. Report CPU excluding setup for both scorers.',
        gate='At least 95% all labels, 95% precision of positives and 10x speedup per '
        'candidate with the 81-shift grid. Otherwise do not scale.',
        shifts=[[0.,0.],[.03,-.03],[-.03,.03],[.06,0.],[0.,.06]]))


def grid():
    return np.array([(x,y) for x in range(-4,5) for y in range(-4,5)])*.015


def run():
    p=_read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    a=F._world(4)
    compiled()
    xy=grid()
    ids=[np.flatnonzero(np.all(np.isclose(xy,h),axis=1))[0] for h in p['shifts']]
    cuts=F._tt991_cuts()
    quick=full=0.
    screened,truth,motion,rows=[],[],[],[]
    with F.H.U.Y.course(a),F.H.S.C.NEAR.local.partner.enabled([]):
        env=F._env(a)
        for i,(cut,d) in enumerate(zip(cuts,anchors(),strict=True)):
            cut.restore(a)
            begin=process_time()
            y=measure(env,cut.args,d,xy)
            quick+=process_time()-begin
            screened.extend(y)
            begin=process_time()
            r=[reference(env,cut.args,d,xy[k]) for k in ids]
            full+=process_time()-begin
            truth.extend(np.stack([v['legal'] for v in r],1))
            motion.extend(np.stack([v['exit'][:,2:5] for v in r],1))
            rows.extend((i,j) for j in range(len(d)))
    y=np.array(screened)
    truth=np.asarray(truth,bool)
    predicted=y[:,ids,0]>0
    positive=predicted&truth
    speed=(full/truth.size)/(quick/(y.shape[0]*len(xy)))
    precision=positive.sum()/predicted.sum()
    acc=np.mean(truth==predicted)
    verror=np.linalg.norm(np.array(motion)-y[:,ids,2:5],axis=2)
    mistakes=np.argwhere(truth!=predicted)
    np.savez_compressed(AUDIT,xy=xy,rows=rows,test=ids,proposals=y,labels=truth,actual_velocity=motion)
    stats=dict(protocol=_hash(PLAN),archive=_hash(AUDIT),n=len(rows),timed=truth.size,labels=int(y[:,:,0].size),
               precision=float(precision),recall=float(positive.sum()/truth.sum()),accuracy=float(acc),
               median_speed_error=float(np.median(verror[positive])),max_speed_error=float(np.max(verror[positive])),
               errors=[[list(rows[i]),int(j),bool(truth[i,j])] for i,j in mistakes],
               positive=int(y[:,:,0].sum()),cpu_quick=quick,cpu_full=full,speedup=speed,
               advance=bool(precision>=.95 and acc>=.95 and speed>=10.))
    print(stats)
    _write(ROOT/'summary.json',stats)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
