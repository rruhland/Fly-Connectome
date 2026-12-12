"""Protect past winning cues with a separate maximum-margin gate for each rescue."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.optimize import minimize, LinearConstraint

from . import tt779_rescue_phase as A, tt786_fresh_clock as F
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt794_protected_cues')
PLAN = ROOT/'protocol.json'
C,X = F.C,F.X


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (A,A.T.L,F,X,C)]
    files.extend([Path(__file__),A.PLAN,A.S.PLAN,C.PLAN,X.PLAN,F.PLAN])
    for i in range(24):
        files.extend([C.resolve('carry',i)[0],Path(_read(X.path('transfer',i))['origin']),F.path('carry',i)])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Fresh Astra proposal. Fit one supporting hyperplane for each of the 13 '
        'TT778 successful rescues versus all 707 TT775 wins. At onset concatenate TT669 '
        'optical key, five reference lags in .18 rad and five increments in .05 rad. '
        'Choose largest positive normalized distance beyond all protected wins capped '
        'at one with nearest cue tie break. Candidate intervention is half the TT779 '
        'drive residual scaled by this gate with unchanged timing override. First screen '
        'whether any new faults can even be addressed. Lock for TT783 then TT786, '
        'including slow activation, before any role sees later rewards. Historical only.',
        gate='If fewer than three lateral faults across both panels change at all, reject '
        'before grading. Otherwise grade all activations including wins against unchanged '
        'and shuffled residuals. Native confirmation would require three rescues without '
        'loss, better than shuffled. No attempt to tune the boundary after inspection.'))


def cue(w):
    v = w['ticks'][0]
    q = np.array(v['q'][:5])
    return np.r_[A.T.L.key(v['x']),(np.array(v['ref'][:5])-q)/.18,(q-w['pre'][-1]['q'][:5])/.05]


def margin(wins,target):
    # Minimum norm n with n·(target - w) >= 1 for every win. Its unit
    # direction is the direction out of the hull at the nearest point.
    delta = target-wins
    res = minimize(lambda n:.5*n@n,np.zeros(len(target)),jac=lambda n:n,method='SLSQP',
        constraints=LinearConstraint(delta,1.,np.inf),options={'ftol':1.e-10,'maxiter':300})
    if not res.success:
        from scipy.optimize import linprog
        z = linprog(np.zeros(len(target)),A_ub=-delta,b_ub=-np.ones(len(wins)),bounds=(None,None))
        if z.status==2:
            return None
        raise ValueError(res.message)
    assert (delta@res.x).min()>=1.-1.e-6
    axis = res.x/np.linalg.norm(res.x)
    b = (wins@axis).max()
    gap = target@axis-b
    assert gap>0
    return axis,b,gap


def choose(z,axes,support,gaps,centers):
    activation = np.clip((axes@z-support)/gaps,0,1)
    if activation.max()<=1.e-10:
        return None
    k = min(np.flatnonzero(activation==activation.max()),key=lambda i:np.linalg.norm(z-centers[i]))
    return int(k),float(activation[k])


def records(name):
    for i in range(24):
        if name=='TT775':
            g = C.resolve('carry',i)[1]
        elif name=='TT783':
            g = X.origin(_read(X.path('transfer',i)))
        else:
            _,g = F.resolve('carry',i)
        for j,p in enumerate(g['points']):
            for k,(w,c) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                yield dict(i=i,j=j,k=k,paid=c['legal'],first=not k and not p['opening_count'],
                    parent=g['points'][0]['card']['id'],slow=bool(c['eligibility'].get('slow')),
                    lateral=p['card']['exposure']=='lateral'),cue(w)


def run():
    A.check()
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    start = process_time()
    rows = list(records('TT775'))
    wins = np.stack([x for c,x in rows if c['paid']])
    assert len(wins)==707
    ids,centers,planes = [],[],[]
    for i in range(16):
        z = _read(A.S.ROOT/f'lesson-{i:02}.json.gz')
        if not z['replay']['legal']:
            continue
        c = z['case']
        x = next(x for r,x in rows if (r['i'],r['j'],r['k'])==(c['parent'],c['point'],c['leg']))
        p = margin(wins,x)
        if p is not None:
            ids.append(i)
            centers.append(x)
            planes.append(p)
    assert ids
    model = [np.stack(a) for a in zip(*planes)]+[np.stack(centers)]
    assert all(choose(x,*model) is None for x in wins)
    results = {}
    for name in ('TT783','TT786'):
        flagged = []
        for c,x in records(name):
            assert c['parent'] not in {r['parent'] for r,_ in rows}
            pick = choose(x,*model)
            if pick:
                a,g = pick
                flagged.append(dict(c,lesson=ids[a],activation=g,distance=float(np.linalg.norm(x-centers[a]))))
        stats = dict(n=len(flagged),wins=sum(r['paid'] for r in flagged),
                     lateral_faults=sum(r['lateral'] and not r['paid'] for r in flagged),
                     opening_wins=sum(r['first'] and r['paid'] for r in flagged),
                     slow=sum(r['slow'] for r in flagged))
        print(name,len(ids),stats)
        results[name] = dict(stats,flags=flagged)
    ok = sum(v['lateral_faults'] for v in results.values())>=3
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),ids=ids,model=[a.tolist() for a in model],
                    results=results,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
