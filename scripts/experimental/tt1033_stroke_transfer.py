"""Test the fixed TT1032 class policies on another archive's unusual approaches."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1032_blended_stroke as W, tt1021_unusual_referee as H
from .tt4_transfer_trial import _read, _write, _hash

P,T = W.P,W.T
ROOT = Path('artifacts/tt1033_stroke_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _hash(W.POLICY)==_read(W.ROOT/'summary.json')['policy']
    files = [Path(__file__),W.PLAN,W.POLICY,W.ROOT/'summary.json',Path(W.__file__),
             Path(P.__file__),Path(T.__file__),Path(H.__file__),Path(H.R.__file__),
             H.PLAN,H.PUBLIC,H.FIXTURE,H.SUMMARY,P.R.PLAN]
    training = {pt['card']['id'] for b in _read(P.R.PLAN)['jobs']
                for pt in _read(Path(b['f']))['points']}
    jobs = H._plan()['jobs']
    held = {pt['card']['id'] for b in jobs for pt in _read(Path(b['f']))['points']}
    assert not held.intersection(training)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Freeze TT1032 and apply it once to every unusual TT994 prior '
        'approach. The comparison control is a 20 percent delay capped at '
        '1.5 controls on the same selected groups. No fitting or policy choice '
        'from TT994. Both operate on the archived optical feedback drive with '
        'real encoder feedback in TT1021. Recompute each learned movement one '
        'drive at a time to check no later command enters the edit. The recorded '
        'continuation would change when playing live. Historical only.',
        gate='TT1032 transfer criteria. Assess gains and losses only on original '
        'award agreements and require >=96 percent agreement, >=4 net gains, '
        '<=2 lost wins, no opening loss and more wins than delay.'))


def baseline(d):
    i = np.arange(len(d))
    t = np.maximum(0.,i-np.minimum(1.5,.20*(i+.5)))
    return np.stack([np.interp(t,i,v) for v in d.T],1)


def check_incremental(program,d,choice,want):
    if choice is None:
        np.testing.assert_array_equal(d,want)
        return
    a = choice['weight']
    target = W.pose(program,choice['pose']) if a else np.zeros_like(d)
    for t in range(len(d)):
        modified = d[t] if a==1. else T.movement(d[:t+1],program[0][0],choice['phase'])[0,-1]
        np.testing.assert_allclose((1.-a)*modified+a*target[t],want[t],rtol=0.,atol=1e-12)


def prepare(policy):
    m = P.B.Y.motor('early')
    cal = P.dynamics(m)
    with np.load(H.PUBLIC) as f:
        public = f['public']
    offers, cases = [],[]
    for b in H._plan()['jobs']:
        pt = _read(Path(b['f']))['points'][b['j']]
        for c in b['cases']:
            row,k = c['row'],c['k']
            assert row==len(offers)
            program = P.forecast(m,public[row],cal)
            g = T.group(program[0])
            d,args = H.H.original(m,pt,k)
            target = W.apply(program,d,policy[g])
            check_incremental(program,d,policy[g],target)
            comparison = baseline(d) if policy[g] else d
            offers.append(np.stack([d,target,comparison]))
            cases.append(dict(i=b['i'],j=b['j'],k=k,group=g,paid=c['paid'],
                    opening=pt['opening_count']+k==0,changed=policy[g] is not None))
    return offers,cases


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    offers,cases = prepare(_read(W.POLICY)['policy'])
    a = P.world()
    cuts = H._load_cuts(H._plan())
    with H.G.course(a),H.H.S.C.NEAR.local.partner.enabled([]):
        env = H.R._env(a)
        y = np.array([H.R._score(a,env,c,d)[0] for c,d in zip(cuts,offers,strict=True)])
    assert y[:,0].tolist()==_read(H.SUMMARY)['teacher_original']
    paid = np.array([c['paid'] for c in cases])
    valid = y[:,0]==paid
    first = np.array([c['opening'] for c in cases])
    groups = np.array([c['group'] for c in cases])
    def stats(mask):
        gains,losses,_ = T.terms(y[mask],paid[mask])
        return dict(n=int(mask.sum()),wins=y[mask].sum(0).tolist(),
                    saved=gains.tolist(),lost=losses.tolist(),
                    opening=(~y[mask&first&paid]).sum(0).tolist())
    all_stats = stats(valid)
    net = all_stats['saved'][1]-all_stats['lost'][1]
    ok = (valid.mean()>=.96 and net>=4 and all_stats['lost'][1]<=2 and
          not all_stats['opening'][1] and all_stats['wins'][1]>all_stats['wins'][2])
    by = {name:stats(valid&(groups==g)) for g,name in enumerate(T.NAMES)}
    print(all_stats,by,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),cases=cases,legal=y.tolist(),
        discrepancies=np.flatnonzero(~valid).tolist(),stats=all_stats,by=by,advance=bool(ok),
        cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]]()
