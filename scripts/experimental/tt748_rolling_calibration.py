"""Measure rehearsal error and demonstration coverage under actual TT742 play."""
from multiprocessing import get_context
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt747_report as J, tt743_tolerated_movement as R
from .tt4_transfer_trial import _read,_write,_hash

G,B,U = J.G,R.T,R.U
ROOT = Path('artifacts/tt748_rolling_calibration')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    src = G.ROOT/'summary.json'
    report = _read(src)
    files = [Path(__file__),Path(G.__file__),Path(J.__file__),Path(R.__file__),Path(U.R.__file__),
             G.PLAN,src,B.BANK,G.M.F.MODEL,B.H.ROOT/'summary.json']
    for i,k in enumerate(report['result']['files']):
        f = G.ROOT/f'rolling-{i:02}.json.gz'
        assert _hash(f)==k
        files.append(f)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Rehearse TT747 on-policy public histories through +10 with unchanged TT742 '
        'readout and nominal TT670 physics. Compare to actual native legal awards on every '
        'receipt. Audit nearest TT476 optical distance at +10 on TT708 and TT710 ordinary '
        'native controls plus TT747. Threshold 0.5 came from exploratory analysis of the '
        'first two historical rosters. No controller changes. Report successes and faults '
        'separately. All data historical.',
        gate='Require >=80% actual fault detection and >=97% win agreement to continue '
        'using nominal single grades as learning feedback on this policy. For studying '
        'coverage require the distance flag to capture half of actual TT747 failures '
        'while affecting <=25% of shots.'))


def collect():
    for i in range(24):
        z = _read(G.ROOT/f'rolling-{i:02}.json.gz')
        first = True
        for j,pt in enumerate(z['points']):
            for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                h = w['pre']+w['ticks'][:11]
                assert len(h)==25 and all(v['x'] is not None and v['x'][4]<-.85 for v in h[14:])
                yield h,(i,j,k),c['legal'],first
                first = False


def distances(p,histories):
    x = np.stack([B.L.key(h[24]['x']) for h in histories])
    return p.policy[10].tree.query(x,k=1)[0]


def exposure(distance,paid):
    high = distance>=.5
    return dict(n=len(high),faults=int(sum(~paid)),flag=int(sum(high)),captured=int(sum(high&~paid)),
                median_win=float(np.median(distance[paid])),median_miss=float(np.median(distance[~paid])))


def confusion(legal,nominal):
    return dict(win=int(sum(legal)),loss=int(sum(~legal)),detected=int(sum(~legal&~nominal)),
                wrong_reject=int(sum(legal&~nominal)),nominal=int(sum(nominal)))


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    p = B.Policy()
    h,keys,paid,first = zip(*collect())
    ok,first = np.array(paid,bool),np.array(first,bool)
    assert sum(first)==24 and sum(~ok)==24
    d = distances(p,h)
    cohorts = {'rolling':exposure(d,ok)}
    for role in ['practice','transfer']:
        rows,meta = B.H.collect(role)
        assert meta['files']==_read(B.H.ROOT/'summary.json')['results'][role]['files']
        x = distances(p,[r['history'] for r in rows])
        cohorts[role] = exposure(x,np.array([r['case']['paid'] for r in rows],bool))
    tasks = [(a,p.build(a[14:25])[2:3]) for a in h]
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        y,seconds = zip(*pool.map(R.trial,tasks,chunksize=2))
    grades = np.vstack(y)
    nom = grades[:,1].astype(bool)
    all_games = confusion(ok,nom)
    high = d>=.5
    stats = dict(all=all_games,opening=confusion(ok[first],nom[first]),high=confusion(ok[high],nom[high]),
                 cohorts=cohorts,main=process_time()-start,cpu=sum(seconds),
                 use_model=bool(all_games['detected']>=.8*sum(~ok) and all_games['wrong_reject']<=.03*sum(ok)),
                 coverage=bool(sum(high&~ok)>=.5*sum(~ok) and sum(high)<=.25*len(high)))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,keys=keys,distance=d.tolist(),
            actual=ok.tolist(),grades=grades.tolist()))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
