"""Measure missed reach and test a visually triggered high center block."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1405_mixed_budget as B, tt1375_rim_audit as R
from . import tt1210_rapid_onset as T, tt1286_court_games as C, tt1366_spin_games as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1435_high_center')
PANELS = dict(tt1286=C.S, tt1366=S.S)


def cue(x):
    if x is None:
        return False
    a, y, z, v, vy, vz = x
    return (vy < -3.5 and vz > 0 and y > -1.22 and z > 1.10
            and abs(a + v * (-1.53-y)/vy) < .20)


def goal(arm, x):
    a, y, _, v, vy, _ = x
    side = a + v * (-1.53-y)/vy
    return R.pose(arm, side, 15., [-1.4, -1.2])[2]


def block(target, ref, limits, sign):
    stride, lo, hi = limits
    ref = np.array(ref)
    u = np.zeros((170, 6))
    for step in range(16):
        u[step,:5] = np.clip((target-ref[:5])/stride[:5], -.8, .8)
        ref = np.clip(ref+stride*u[step], lo, hi)
    return sign*u


def gap(arm, packets):
    """Interpolate recorded optical coordinates and encoders between consecutive ticks."""
    samples = []
    for j, (p, b) in enumerate(zip(packets, packets[1:])):
        if p['x'] is None or b['x'] is None:
            continue
        for f in np.arange(8)/8:
            a = np.array(p['x'][:3]+p['q'])
            d = np.array(b['x'][:3]+b['q'])
            samples.append([j+f, *(a+f*(d-a))])
    xyz = np.asarray(samples)
    center, normal = R.frame(arm, xyz[:,4:])
    offset = xyz[:,1:4]-center
    radial = np.linalg.norm(np.cross(offset,normal),axis=1)
    depth = abs((offset*normal).sum(1))
    distance = np.hypot(np.maximum(radial-.076,0),np.maximum(depth-.006,0))
    i = np.argmin(distance)
    return dict(tick=xyz[i,0], ball=xyz[i,1:4].tolist(), center=center[i].tolist(),
                delta_mm=(1000*offset[i]).tolist(), radial_mm=1000*radial[i],
                clearance_mm=1000*distance[i]-20, normal=normal[i].tolist())


def trial(a, arm, pt, row, w, j):
    k = row['leg']
    d = pt['placements']['delivered'][k]
    case = dict(leg=k,arrival=T.O.A.receipts.arrival(pt['events'],d))
    x = w['ticks'][j]['x']
    q = goal(arm,x)
    tape = np.array(pt['actions'][w['t']+j:w['t']+j+170])
    results = {}
    with T.T.course(a), PANELS[row['panel']].enabled(a), T.S.C.NEAR.local.partner.enabled([]):
        saved, _, _, ref, history = T.setup(a,pt,w,j)
        assert history == (w['pre']+w['ticks'][:j])[-14:]
        assert ref.tolist() == w['ticks'][j]['ref']
        assert a.joints.tolist() == w['ticks'][j]['q']
        for name,sign in [('prior',0),('raise',1),('opposite',-1)]:
            u = block(q,ref,T.S.M.WORLD[0][1][2:],sign) if sign else tape
            out = T.O.branch(case,saved,u)
            if not sign:
                assert out['legal']==row['paid'] and bool(out['hit'])==row['touched']
            results[name] = dict(out, events_detail=[e for e in a.events if e['step']>w['t']+j],
                                 commands_issued=u[:out['ticks']].tolist())
    print(row['launch'], [(name,r['hit'],r['legal']) for name,r in results.items()],flush=True)
    return dict(prefix=row['prefix'],j=j,x=x,goal=q.tolist(),results=results)


def run():
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    T.S.C.worker([1])
    a = T.S.M.WORLD[0][0]
    a.max_steps = 1000000
    src = B.ROOT/'summary.json'
    table = _read(src)
    rows = B.collapse(table['rows'])
    arm = R.rotary.Arm()
    misses, tests = [], []
    files = [src,Path(__file__),R.rotary.MODEL,*[Path(m.__file__) for m in
             (B,R,R.rotary,T,T.O,*PANELS.values())]]
    for r in rows:
        f = B.BASE / next(s for s in B.SOURCES if s.startswith(r['panel'])) / f"prior-{r['slot']:02}.json.gz"
        assert _hash(f)==table['pins'][str(f)]
        files.append(f)
        pt = _read(f)['points'][r['point']]
        w = pt['windows'][r['leg']]
        assert w['ticks'][0]['x']==r['onset']
        if not r['touched']:
            misses.append(dict(r,**gap(arm,w['ticks'])))
        j = next((i for i,p in enumerate(w['ticks']) if cue(p['x'])),None)
        if j is not None:
            tests.append(trial(a,arm,pt,r,w,j))
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(ROOT/'summary.json',dict(pins=pins,n=len(rows),earned=sum(bool(r['leg']) for r in rows),
                                    misses=misses,tests=tests,cpu=process_time()-start))
    print(len(rows),len(misses),len(tests),process_time()-start)


if __name__=='__main__':
    run()
