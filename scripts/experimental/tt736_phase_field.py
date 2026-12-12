"""Evaluate a continuous optical drive indexed by remaining time on recorded public approaches."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from scipy.spatial import cKDTree
from . import tt716_shared_reflex as R
from .tt4_transfer_trial import _read,_write,_hash

M,H,E = R.M,R.H,R.E
ROOT = Path('artifacts/tt736_phase_field')
PLAN = ROOT/'protocol.json'
ROLES = ('original','crossing','phase','anchor')
SCALE = np.array([2.,.16,.08,.88,.7,1.35])


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    M.F.check()
    H.check()
    files = [Path(__file__),Path(R.__file__),Path(E.__file__),E.F.CPP,M.F.MODEL,M.BANK,
             Path(M.F.__file__),Path(H.__file__),H.ROOT/'summary.json',H.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT712 practice 349 unchanged approaches. Direct TT655 optical drive vs '
        'same local affine regression in crossing coordinates vs resampling each neighboring '
        'teacher drive at the requested remaining time before fitting. Anchor combines original '
        'and the increment of phase over crossing at equal strength. Clamp sampling to first and '
        'last teacher command. Use all 960 earlier TT476 lessons, same K encoder feedback, ten '
        'ticks from cue +10 and same nominal TT656 evaluator throughout. Only the cue +10 sight '
        'enters. Separately quantify how the projected crossing moves during original play.',
        gate='Require either aligned field to match ordinary legal count with <=4 regressions '
        'and >=1 rescue, and beat unaligned crossing to test on TT710. Otherwise stop replacing '
        'the original movement by this representation. No fresh starts or online claim.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def project(x):
    x = np.asarray(x)
    t = (-1.53-x[...,1])/x[...,4]
    return np.stack([60*t,x[...,0]+x[...,3]*t,x[...,2]+x[...,5]*t-4.905*t*t,
                     x[...,3],x[...,4],x[...,5]-9.81*t],axis=-1)


def sample(drives,index):
    z = np.clip(index,0.,drives.shape[1]-1.)
    low = np.floor(z).astype(int)
    high = np.minimum(low+1,drives.shape[1]-1)
    ids = np.arange(len(drives))[:,None]
    return drives[ids,low]+(z-low)[...,None]*(drives[ids,high]-drives[ids,low])


class Field:
    def __init__(self,actor):
        self.actor = actor
        bank = actor.opt
        x = bank.x*np.array([.16,.31,.12,.88,.7,1.35])+[0.,-1.,.95,0.,-3.7,0.]
        self.x = project(x)/SCALE
        self.tree = cKDTree(self.x)
        self.y = bank.y[:,-50:].reshape(-1,10,5)

    def read(self,x):
        k = project(x)/SCALE
        d,i = self.tree.query(k,k=80)
        delta = self.x[i]-k
        z = np.c_[np.ones(len(i)),delta]
        weights = np.maximum(d,.12)**-2
        a = z.T*(weights/weights.sum())
        reg = np.diag([0.]+[.025]*len(k))
        coeff = np.linalg.solve(a@z+reg,a)[0]
        y = self.y[i]
        index = np.arange(10)[None,:]+delta[:,0,None]*SCALE[0]
        aligned = sample(y,index)
        return coeff@y.reshape(len(i),50),coeff@aligned.reshape(len(i),50)


def prepare(rows,model):
    f = Field(model.actor)
    data = []
    for r in rows:
        h = r['history'][:25]
        x,q,ref = [np.array(h[24][a]) for a in ('x','q','ref')]
        k = M.D.E.T.J.key(x,q,ref,h[23]['q'])
        base = model.actor.opt.predict(k[:6])[-50:]
        cross,phase = f.read(x)
        d = np.stack([base,cross,phase,base+phase-cross]).reshape(-1,10,5)
        data.append((h,d,model.actor.gain,model.limits[0]))
    return data


def grade(arg):
    start = process_time()
    h,d,gain,stride = arg
    E.D.T.fast.load_state(R.grader,h,24)
    q,prev,ref = np.array(h[-1]['q']),np.array(h[-2]['q']),np.array(h[-1]['ref'])
    z = E.grade(R.grader,d,gain,q,prev,ref,stride)
    return z,process_time()-start


def motion(rows):
    out = []
    for j in (1,3,5,7):
        shifts = []
        for r in rows:
            h = r['history']
            x = h[24+j]['x'] if len(h)>24+j else None
            if x is not None and x[4]<-.85:
                shifts.append((project(x)-project(h[24]['x']))[:3]+[j,0.,0.])
        out.append(dict(tick=j,n=len(shifts),quantiles=np.quantile(np.abs(shifts),[.5,.9],axis=0).tolist()))
    return out


def run():
    check()
    rows,meta = H.collect('practice')
    assert meta['files']==_read(H.ROOT/'summary.json')['results']['practice']['files']
    with np.load(M.BANK) as z:
        model = M.Model(z)
    start = process_time()
    data = prepare(rows,model)
    fit = process_time()-start
    E.F.compiled()
    with get_context('fork').Pool(4,initializer=R.init) as pool:
        y,cpu = zip(*pool.map(grade,data,chunksize=3))
    v = np.stack(y)
    stats = R.summary(v,np.array([r['first'] for r in rows]))
    n = stats['legal']
    stats['advance'] = [j for j in (2,3) if n[j]>=n[0] and n[j]>n[1] and stats['lost'][j]<=4 and stats['saves'][j]]
    stats['correct'] = int(sum((v[:,0,1]>0)==[r['case']['paid'] for r in rows]))
    print(stats,fit,sum(cpu))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,stats=stats,motion=motion(rows),
        prepare_cpu=fit,grade_cpu=sum(cpu),arrivals=[r['case']['arrival'] for r in rows],grades=v.tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
