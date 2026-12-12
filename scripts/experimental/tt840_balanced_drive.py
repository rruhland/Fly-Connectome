"""Rebalance nearby movements to displace their mean projected target as a unit."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt839_anticipated_offset as F
from .tt4_transfer_trial import _read,_write,_hash

A,P,D,U,T = F.A,F.A.P,F.D,F.A.P.U,F.T
ROOT = Path('artifacts/tt840_balanced_drive')
PLAN = ROOT/'protocol.json'
ROLES = ('original','balanced','reverse','no_bias')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(F.ROOT/'summary.json')
    assert s['advance'] and s['rows']==_hash(F.ROOT/'rows.json.gz')
    files = [Path(m.__file__) for m in (A,P,D,F,T,T.Q,T.L,P.P.J,U.R,U.E)]
    files += [Path(__file__),F.PLAN,F.ROOT/'summary.json',F.ROOT/'rows.json.gz',F.L.PLAN,T.BANK,U.E.F.CPP]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='TT839 carry and no_bias predictions before award at +6 on '
        'unchanged history. For predicted radius >=70 mm shift the weighted '
        'donor crossing toward the predicted error vector to leave a 45 mm '
        'residual. Keep mass and minimize weight change in the distance kernel '
        'with protection for crossing time and velocity. Limit extra L1 to '
        'one. Use updated weights at each tick through +10. Keep TT806 '
        'adjustments at +10 on propagated posture. Historical nominal model '
        'TT670 with archived optics. Carry changes the forecast features '
        'only through prior original awards. No TT838 gate. Compare reverse '
        'and dropping bias features in the warning. Histories and original '
        'errors seen. No future information in drives.',
        gate='Carry first, no_bias second. On last three panels require +4 net, '
        '<=1 lost, >=2 actual lateral failures also saved, zero openings '
        'spoiled, better than reverse, original agreement >=80%. No net harm '
        'on TT775 and >=2 panels with gains on remaining rosters.'))


def balance(p,j,model,x,shift):
    idx,w,hat = A.weights(model,T.L.key(x))
    z = p[j][idx]
    # Center to keep the sum of coefficients exactly one. Update with least
    # squared change relative to local distance weights, subject to the two
    # crossing constraints. Penalize correlated changes in phase and angles.
    z = z-w@z
    other = z[:,[0,3,4,5]]/[2.,.5,.5,1.]
    cross = z[:,1:3]
    wt = w[:,None]
    op = wt*cross-(wt*other)@np.linalg.solve(np.eye(4)+other.T@(wt*other),other.T@(wt*cross))
    add = op@np.linalg.solve(cross.T@op+1.e-10*np.eye(2),shift)
    add /= max(1.,np.sum(abs(add)))
    assert abs(add.sum())<1.e-6
    return T.Q.decode((hat+add)@model.y[idx,:40])[0]


def bank(m):
    return {j:np.stack([F.L.view(v) for v in model.x*[.16,.31,.12,.88,.7,1.35]+[0,-1,.95,0,-3.7,0]])
            for j,model in enumerate(m.policy.policy) if 6<=j<=10}


def shift(z):
    r = np.linalg.norm(z)
    if r>=F.THRESH:
        return np.asarray(z)[[0,2]]*(min(.045,r-.045)/r)


def cases(m,p):
    files = _read(F.L.PLAN)['sources']
    for v in _read(F.ROOT/'rows.json.gz'):
        a,b = map(shift,v['pred'][-2:])
        if a is None and b is None:
            continue
        pt = _read(Path(files[v['n']][v['i']]))['points'][v['j']]
        w = pt['windows'][v['k']]
        h = w['pre']+w['ticks'][:11]
        d = F.E.A.drive(m,h)
        scores = [P.P.grade(m,h,d)]
        for move in (b,None if b is None else -b,a):
            if move is None:
                scores.append(scores[0])
                continue
            alt = d.copy()
            for j in range(6,11):
                pred = balance(p,j,m.policy.policy[j],h[14+j]['x'],move)
                alt[j:] = pred[j:]
            scores.append(P.P.grade(m,h,alt))
        yield dict(v,grades=scores)


def run():
    for f in (PLAN,F.L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    U.E.F.compiled()
    U.init()
    m = D.Motor()
    rows = list(cases(m,bank(m)))
    stats = P.P.R.stats
    panels = [stats([v for v in rows if v['n']==j]) for j in range(4)]
    held = stats([v for v in rows if v['n']])
    def ok(i):
        return (held['legal'][i]>=held['legal'][0]+4 and held['lost'][i]<=1
                and held['lateral'][i]>=2 and not held['opening'][i] and held['legal'][i]>held['legal'][2]
                and held['agree']>=.8*held['n'] and panels[0]['legal'][i]>=panels[0]['legal'][0]
                and sum(v['legal'][i]>v['legal'][0] for v in panels[1:])>=2)
    choice = next((i for i in (1,3) if ok(i)),None)
    print(held,panels[0],choice)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,rows=rows,panels=panels,
        held=held,choice=choice,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
