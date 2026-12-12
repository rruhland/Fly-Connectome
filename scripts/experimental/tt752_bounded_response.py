"""Measure authority after rate limits and allocate correction effort across joints."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import lsq_linear
from . import tt751_rim_transfer as V, tt748_rolling_calibration as K
from .tt4_transfer_trial import _read,_write,_hash

H,B,U = V.H,K.B,K.U
ROOT = Path('artifacts/tt752_bounded_response')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    V.check()
    files = [Path(__file__),V.PLAN,H.PLAN,Path(V.__file__),Path(H.__file__),K.PLAN,
             H.MODEL,B.H.ROOT/'summary.json']
    for m in (H,V):
        f = m.ROOT/'summary.json'
        files.append(f)
        for name,digest in _read(f)['files'].items():
            assert _hash(m.ROOT/name)==digest
            files.append(m.ROOT/name)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='An exploratory response audit indicates that rescaling all joint corrections '
        'after inversion cut requested 25 mm to under 5 mm in the linear model. Compare '
        'TT750 with box-constrained joint allocation at equal per-command cap and a version '
        'of the latter matched to TT750 total drive norm. Same forecast, eligibility, '
        'orientation constraint, 25 mm target and regularization. Confirm expected height '
        'change after scaling, then check actual legal outcomes in TT656 nominal rehearsal '
        'on TT750 and TT751 and use their three native grades for calibration. Also grade '
        'TT708 ordinary fixed drive approaches at the same threshold. No scoring in actor.',
        gate='Require >=2x predicted median height response in all sets, >=4 more nominal '
        'wins pooled vs original correction with <=3 losses and no net loss in any set. '
        'Report native agreement for all three previously tested signs. Stop this change '
        'before native play if the rehearsal fails.'))


def check():
    V.check()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def system(m,t,path):
    op,target = [],[]
    for i in range(int(np.rint(t))-1,int(np.rint(t))+2):
        if i<1 or i>10:
            continue
        q = path[i]
        diff = np.eye(5)*.001
        p = m.mapper.predict(np.vstack([q,q+diff,q-diff]))
        j = (p[1:6]-p[6:]).T/.002
        n = p[0,3:]
        dz = -.025*(np.array([0.,0.,1.])-n[2]*n)
        op.append(j@m.impulse[i]*np.repeat([1.,.18],3)[:,None])
        target.append(np.r_[dz,np.zeros(3)])
    return np.vstack(op),np.concatenate(target)


def bounded(mat,b):
    problem = np.vstack([mat,.003*np.eye(50)])
    sol = lsq_linear(problem,np.r_[b,np.zeros(50)],bounds=(-.4,.4),method='bvls')
    assert sol.success
    return sol.x


def alternatives(m,t,path):
    mat,b = system(m,t,path)
    raw = np.linalg.solve(mat.T@mat+.003**2*np.eye(50),mat.T@b)
    prior = raw/max(1.,abs(raw).max()/.4)
    constrained = bounded(mat,b)
    equal = constrained*np.linalg.norm(prior)/max(1.e-12,np.linalg.norm(constrained))
    u = np.stack([prior,constrained,equal])
    expected = -(np.vstack([raw,u])@mat.T)[:,2::6].mean(1)
    return np.vstack([np.zeros(50),prior,-prior,constrained,equal]).reshape(-1,10,5),expected


def inputs(name):
    if name=='rolling':
        for h,key,paid,first in K.collect():
            yield key,h,paid,first
    else:
        rows,meta = B.H.collect(name)
        assert meta['files']==_read(B.H.ROOT/'summary.json')['results'][name]['files']
        for r in rows:
            c = r['case']
            yield (int(c['origin'][-10:-8]),c['point'],c['leg']),r['history'][:25],c['paid'],r['first']


def native(name):
    out = {}
    if name!='practice':
        m = H if name=='rolling' else V
        for f in _read(m.ROOT/'summary.json')['files']:
            z = _read(m.ROOT/f)
            c = z['source']
            for r in z['rows']:
                out[(c['parent'],c['point'],r['leg'])] = r
    return out


def course(m,name):
    records = native(name)
    results = []
    for key,h,paid,first in inputs(name):
        a = h[-1]
        q,prev,ref = np.array(a['q']),np.array(h[-2]['q']),np.array(a['ref'])
        x = a['x']
        d = (m.policy.read(10,x)[0][10:] if name=='rolling' else
             m.actor.opt.predict(B.L.key(x))[-50:].reshape(10,5))
        height,t,path = m.predict(x,q,prev,ref,d)
        if height>H.CUT:
            continue
        u,lift = alternatives(m,t,path)
        actual = [paid]
        if name!='practice':
            r = records.pop(key)
            np.testing.assert_allclose(r['delta'],u[1],atol=1.e-10,rtol=0.)
            actual = [z['legal'] for z in r['results']]
            assert actual[0]==paid
        U.E.D.T.fast.load_state(U.T.grader,h,24)
        y = U.E.grade(U.T.grader,d+u,m.actor.gain,q,prev,ref,m.limits[0])
        results.append(dict(key=key,first=first,actual=actual,grades=y.tolist(),lift=lift.tolist()))
    assert not records
    return results


def stats(rows):
    legal = np.array([r['grades'] for r in rows])[:,:,1].astype(bool)
    actual = np.array([r['actual'] for r in rows])
    first = np.array([r['first'] for r in rows])
    return dict(n=len(rows),legal=legal.sum(0).tolist(),opening=legal[first].sum(0).tolist(),
                gains=(legal&~legal[:,1:2]).sum(0).tolist(),lost=(~legal&legal[:,1:2]).sum(0).tolist(),
                agree=(legal[:,:actual.shape[1]]==actual).sum(0).tolist(),
                lift=np.median([r['lift'] for r in rows],axis=0).tolist())


def run():
    check()
    start = process_time()
    m = H.Height()
    U.E.F.compiled()
    U.init()
    rows = {name:course(m,name) for name in ['rolling','transfer','practice']}
    s = {name:stats(r) for name,r in rows.items()}
    pool = sum(v['legal'][3]-v['legal'][1] for v in s.values())
    advance = pool>=4 and sum(v['lost'][3] for v in s.values())<=3 and all(
        v['lift'][2]>=2*v['lift'][1] and v['legal'][3]>=v['legal'][1] for v in s.values())
    print(s,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=s,rows=rows,advance=advance,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
