"""Preserve raw drive clipping and refresh the +10 public readout after four early edits."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1084_teacher_timing as W, tt1038_motion_rehearsal as R
from . import tt1014_gate as Gate, tt976_phase_learning as U
from .tt4_transfer_trial import _hash, _read, _write

A,X,Y = W.A,W.X,U.Y
ROOT = Path('artifacts/tt1100_early_rehearsal')
PLAN = ROOT/'protocol.json'
OUT = ROOT/'checks.npz'


def target(x):
    if x is None or x[4]>=-4.35 or x[2]>=.965:
        return False
    t = (-1.40-x[1])/x[4]
    return bool(0.<t<.095 and x[0]+t*x[3]>.26)


def eligible(move,x):
    return bool(target(x) and not move.slow and not (move.choice or {}).get('early')
                and not (move.route or {}).get('use') and move.d.shape==(20,5))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = A.featuresources()
    games = _read(A.T.PLAN)['games']
    keys = []
    for f in games:
        for j,pt in enumerate(_read(Path(f))['points']):
            for k,w in enumerate(pt['windows']):
                if target(w['ticks'][6]['x']):
                    keys.append((f,j,k))
    indices = [next(i for i,(key,_) in enumerate(src) if key==z) for z in keys]
    paths = [Path(__file__),Path(Y.__file__),Path(Y.J.C.__file__),Path(A.__file__),
             Path(R.__file__),Path(R.T.__file__),Path(U.__file__),Path(X.F.__file__),
             X.B.ROWS,W.PLAN,W.ROOT/'summary.json',A.PLAN,A.F.PLAN,A.F.TEST,A.F.FIXTURE,
             R.PLAN,R.ROOT/'summary.json',*map(Path,games)]
    _write(PLAN,dict(indices=indices,pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in paths},
        method='TT969 practice cohort selected after TT1084. All ordinary +6 shots '
        'with camera y speed below -4.35 m/s, height below .965 m, projected '
        'x above .26 m at y=-1.40 in under 95 ms. Capture the actual pre-clipping '
        'drives for the next four commands, then the +10 public movement prior '
        'before body correction. For each practice motion, run TT951 with trace, '
        'refresh the +10 body-dependent readout and run TT951 again. Hold archived '
        'camera estimates through +10 only for training. Check all originals. '
        'Compare earlier TT1036 changes under fixed and refreshed tails to '
        'establish feasibility. Preserve exact raw-drive offset order in play.',
        gate='Require exact original q, prev and reference through +10 within 1e-11 '
        'and unchanged awards on every eligible case. Require two or more '
        'corrected teacher wins to optimize a shared movement.'))


def packet(m,mem,pt,k):
    w = pt['windows'][k]
    m.pre = w['pre']
    move = Y.Select(m,mem)
    prev = np.asarray(w['pre'][-1]['q'])
    raw = np.zeros((32,5))
    for j,r in enumerate(w['ticks'][:11]):
        x,q,ref = r['x'],np.array(r['q']),np.array(r['ref'])
        u = move.step(j,x,q,prev,ref,m.limits)
        assert u.tolist()==pt['actions'][w['t']+j]
        if j==6 and not eligible(move,x):
            return None
        if 6<=j<10:
            raw[j-6] = move.d[j]
            check = m.actor.act('optical',raw[j-6],q,prev,ref,m.limits)
            np.testing.assert_array_equal(check,u)
        if j<10:
            prev = q
    assert j==10 and x is not None and x[4]<-.85
    raw[4:14] = move.d[10:]
    initial = m.policy.read(10,x)[0][10:].copy()
    return dict(raw=raw,initial=initial,x=x,prev=prev,q=q,ref=ref,mem=mem,active=m.policy.active,
                cue=np.array(w['ticks'][6]['x']),x8=np.array(w['ticks'][8]['x']))


def packets(m,sources):
    records = []
    for f,j,k in sources:
        game = _read(Path(f))
        mem = Y.G.Memory('carry',game['start'])
        for b in game['points'][:j]:
            for c in b['credit']:
                mem.update(c['eligibility'],c['legal'])
        pt = game['points'][j]
        for c in pt['credit'][:k]:
            mem.update(c['eligibility'],c['legal'])
        records.append(packet(m,mem,pt,k))
    return records


def traced(sim,args,d):
    trace = np.full((len(d),120,17),np.nan)
    call = sim.trajectories
    def wrapper(*a,**kwargs):
        return call(*a,**kwargs,traces=trace)
    with patch.object(sim,'trajectories',wrapper):
        y = R.T.measure(sim,args,d)
    return dict(y,trace=trace[:,:32],drive=d)


def refresh(m,p,trace):
    m.policy.active = p['active']
    tail,errors = [],[]
    for b in trace:
        q,prev,ref = (np.r_[v,p[k][5]] for k,v in [
            ('q',b[4,6:11]),('prev',b[3,6:11]),('ref',b[3,11:16])])
        assert np.isfinite(np.r_[q,prev,ref]).all()
        d,_ = m.readout(p['mem'],p['x'],q,prev,ref,p['initial'].copy())
        tail.append(d)
        errors.append(max(np.max(abs(v-p[k])) for k,v in [('q',q),('prev',prev),('ref',ref)]))
    return np.array(tail),np.array(errors)


def trials(sim,args,m,p,changes):
    d = np.repeat(p['raw'][None],len(changes),axis=0)
    d[:,:4] += changes
    old = traced(sim,args,d)
    tail,errors = refresh(m,p,old['trace'])
    d = d.copy()
    d[:,4:14] = tail
    updated = traced(sim,args,d)
    np.testing.assert_allclose(updated['rates'][:,:4],old['rates'][:,:4],rtol=0.,atol=1e-11)
    return old,updated,errors


def training(m):
    ids = _read(PLAN)['indices']
    src,cuts = A.featuresources(),X.F._tt991_cuts()
    lessons = {r['i']:r for r in _read(X.B.ROWS)['rows']}
    records = packets(m,[src[i][0] for i in ids])
    with np.load(A.F.FIXTURE) as f:
        paid = f['legal']
    for i,p in zip(ids,records,strict=True):
        if p is None:
            continue
        hint = np.zeros((4,5))
        if i in lessons and lessons[i]['solved']:
            h = lessons[i]['history']
            hint = np.array(h[-1]['drive'])[:4]-np.array(h[0]['drive'])[:4]
        yield i,cuts[i],p,hint,paid[i]


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    begin = process_time()
    a = X.F._world(0)
    m = Y.motor('early')
    rows = []
    with Y.course(a),Y.G.S.C.NEAR.local.partner.enabled([]):
        sim = X.F._env(a).engine.predict
        for i,cut,p,hint,paid in training(m):
            cut.restore(a)
            old,new,e = trials(sim,cut.args,m,p,np.stack([np.zeros_like(hint),hint]))
            error = max(e[0],np.max(abs(new['drive'][0]-p['raw'])))
            rows.append(dict(index=i,cue=p['cue'],paid=paid,raw=p['raw'],delta=hint,error=error,
                             fixed=old['legal'],updated=new['legal']))
            print(i,paid,error,old['legal'],new['legal'],flush=True)
    out = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(OUT,**out)
    agree = np.all(out['fixed'][:,0]==out['paid']) and np.all(out['updated'][:,0]==out['paid'])
    extra = out['updated'][:,1]&~out['paid']
    err = float(out['error'].max())
    s = dict(protocol=_hash(PLAN),data=_hash(OUT),cases=len(rows),eligible=out['index'].tolist(),
             match=bool(agree),error=err,extra=out['index'][extra].tolist(),paid=int(out['paid'].sum()),
             advance=bool(agree and err<1e-11 and extra.sum()>=2),cpu=process_time()-begin)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
