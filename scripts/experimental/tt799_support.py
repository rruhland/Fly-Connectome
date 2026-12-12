"""How sensitive is the predicted motion to the finite set of demonstrations?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt798_early_authority as E
from .tt4_transfer_trial import _read,_write,_hash

A,M,T = E.A,E.M,E.A.T
ROOT = Path('artifacts/tt799_support')
PLAN = ROOT/'protocol.json'
KEYS = ('pose','drive','distance','extrapolation','width','height')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (E,T,T.Q,T.L,T.M.F.D.E.T.J,M,E.H,E.H.C)]
    files.extend([Path(__file__),E.PLAN,T.BANK])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Estimate sampling variation of the learned direct movement at +6 using '
        'a centered infinitesimal jackknife over the 80 TT742 neighbors. Vary empirical '
        'weights, retain fixed regularization and neighbor set. Propagate the influence '
        'of each previous demonstration on future drives to a single estimated contact '
        'pose via the learned TT750 linear impulse extended in TT798. No trial actions, '
        'no geometry or future data in predictor. Compare scalar pose variation to '
        'drive variation, nearest distance, absolute equivalent weight, projected width '
        'and minus forecast contact height. All ordinary TT788 historical offers. '
        'Rank actual faults separately in each roster on lateral and compact. '
        'Inspect only the top fifth in each group as a hypothetical practice budget.',
        gate='Allocate targeted practice via pose variation if lateral fault rank AUC '
        '>=.70 on at least two rosters and top fifth captures at least half of all '
        'lateral faults, more than width and distance. No deployment claims.'))


def influence(b,key):
    dist,ids = b.tree.query(key,k=80)
    design = np.column_stack([np.ones(len(ids)),b.x[ids]-key])
    w = np.maximum(dist,.12)**-2
    w /= w.sum()
    op = design.T*w
    system = op@design+np.diag(np.r_[0.,np.full(len(key),.025)])
    y = b.y[ids,:40]
    beta = np.linalg.solve(system,op@y)
    weights = np.linalg.solve(system,op)[0]
    residual = y-design@beta
    # Perturb one log weight, then renormalize all 80. Summed effects cancel.
    raw = weights[:,None]*residual
    effect = raw-w[:,None]*raw.sum(0)
    return beta[0],effect,float(dist[0]),float(abs(weights).sum())


def predict(m,op,w):
    a,b = w['ticks'][5:7]
    x = b['x']
    code,change,distance,l1 = influence(m.policy.policy[6],T.L.key(x))
    d = T.Q.decode(code)[0,6:]
    height,t,path = E.predict(m,x,b['q'],a['q'],b['ref'],d)
    changes = T.Q.decode(change)[:,6:].reshape(len(change),70)
    i = round(t)
    q = path[i]
    delta = np.eye(5)*.001
    pose = m.mapper.predict(np.vstack([q+delta,q-delta]))
    jac = (pose[:5]-pose[5:]).T/.002
    response = (jac@op[i])*np.repeat([1.,.18],3)[:,None]
    width = abs(x[0]+x[3]*(-1.53-x[1])/x[4])
    return dict(pose=float(np.linalg.norm(changes@response.T)),drive=float(np.linalg.norm(changes)),
                distance=distance,extrapolation=l1,width=width,height=float(-height))


def stats(rows):
    paid = np.array([r['paid'] for r in rows])
    def measure(k):
        val = np.array([r[k] for r in rows])
        delta = val[~paid,None]-val[None,paid]
        order = np.argsort(-val,kind='stable')[:round(.2*len(rows))]
        return dict(auc=float(((delta>0)+.5*(delta==0)).mean()),
                    caught=int((~paid[order]).sum()),selected=len(order))
    return dict(n=len(rows),faults=int((~paid).sum()),scores={k:measure(k) for k in KEYS})


def run():
    for f in (PLAN,E.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    m = M.Motor()
    op = E.impulse(m)
    rows,panels = [],{}
    for name in E.PANELS:
        for i in range(24):
            z,g = E.game(name,i)
            for j,p in enumerate(g['points']):
                for k,(w,v) in enumerate(zip(p['windows'],p['credit'],strict=True)):
                    if v['eligibility'].get('slow'):
                        continue
                    rows.append(dict(panel=name,i=i,j=j,k=k,paid=v['legal'],exposure=p['card']['exposure'],
                                     **predict(m,op,w)))
        panels[name] = {group:stats([r for r in rows if r['panel']==name and r['exposure']==group])
                        for group in ('compact','lateral')}
        a = panels[name]['lateral']
        print(name,a['n'],a['faults'],[(k,round(v['auc'],3),v['caught']) for k,v in a['scores'].items()])
    lat = [v['lateral'] for v in panels.values()]
    caught = {k:sum(r['scores'][k]['caught'] for r in lat) for k in KEYS}
    ok = (sum(r['scores']['pose']['auc']>=.70 for r in lat)>=2 and
          caught['pose']>=.5*sum(r['faults'] for r in lat) and
          caught['pose']>max(caught['width'],caught['distance']))
    print('advance',ok,caught)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),panels=panels,lateral=caught,advance=ok,
                                   rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
