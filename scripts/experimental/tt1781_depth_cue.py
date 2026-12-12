"""Calibrate a depth cue using only the public optical track before reversal."""
from pathlib import Path
from math import sqrt
import sys
import numpy as np
from . import tt1405_mixed_budget as B
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1781_depth_cue')
PLAN = ROOT/'protocol.json'
PANELS = [1366,1451,1502,1507,1543,1605,1652,1703,1745]
SUB = {1507:'target',1605:'prior',1652:'prior',1745:'prior'}
HEIGHT = .78
DEEP = 1.10


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(B.__file__)]
    sources = []
    for panel in PANELS:
        folder, = ROOT.parent.glob(f'tt{panel}_*')
        role = 'fixed' if panel in (1605,1652) else 'prior'
        folder /= SUB.get(panel,'')
        audit = folder/f'{role}.json'
        files.append(audit)
        for i,h in enumerate(_read(audit)['files']):
            f = folder/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            sources.append([panel,i,str(f)])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        sources=sources,method='After prior depth counts, prequential optical calibration. '
        'For every distinct earned trajectory, estimate near-side bounce depth from '
        'one public packet at onset or six controls later assuming gravity and table '
        'height. Regress bias against optical time and speed using only preceding '
        'games with an observed down to up reversal, including prior failures. '
        'Freeze an early copy after TT1543. Compare later depth >=1.10 detections, '
        'false alarms, lead and prior wins at risk. Historical, diagnostic only.',
        gate='For use in stroke practice seek >=75% of later deep shots flagged '
        'and <=2 false alarms at +6 for online. No controller changes.'))


def cue(x):
    if x is None:
        return None
    _, y, z, vx, vy, vz = x
    if vy>=0 or vz>=0 or z<HEIGHT:
        return None
    t = (vz+sqrt(vz*vz+19.62*(z-HEIGHT)))/9.81
    return -y-vy*t, np.array([1.,t*6, t*t*30, (vy+4)*t*6, abs(vx)*t*6])


def optical_target(ticks):
    for a,b in zip(ticks,ticks[1:]):
        u,v = a['x'],b['x']
        if u and v and u[5]<0<v[5] and u[4]<0 and v[4]<0 and u[2]<.90:
            return -u[1]+u[4]*(u[2]-HEIGHT)/u[5]
    return None


class Depth:
    def __init__(self):
        self.gram = np.eye(5)
        self.rhs = np.zeros(5)

    def estimate(self,x):
        c = cue(x)
        if c is None:
            return None
        base,features = c
        return float(base+features@np.linalg.solve(self.gram,self.rhs))

    def update(self,x,target):
        c = cue(x)
        if c is not None and target is not None:
            base,features = c
            self.gram += np.outer(features,features)
            self.rhs += features*(target-base)


def grade(rows,mode):
    pos = [r for r in rows if r[mode] is not None and r[mode]>=DEEP]
    deep = [r for r in rows if r['depth']>=DEEP]
    caught = [r for r in pos if r['depth']>=DEEP]
    err = [abs(r[mode]-r['depth']) for r in deep if r[mode] is not None]
    return dict(n=len(rows), deep=len(deep), caught=len(caught), false=len(pos)-len(caught),
                risk=sum(r['paid'] for r in pos), mae=float(np.mean(err)) if err else None,
                min_lead=min((r['lead'] for r in caught),default=None))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    reports = {}
    for j in [0,6]:
        old,online,cold = Depth(),Depth(),Depth()
        seen,rows = set(),[]
        for panel,i,f in p['sources']:
            batch = []
            for pt in _read(Path(f))['points']:
                for r in B.point_rows(pt,i,str(panel)):
                    k = r['leg']
                    if not k or r['prefix'] in seen:
                        continue
                    seen.add(r['prefix'])
                    w = pt['windows'][k]
                    ticks = w['ticks']
                    x = ticks[j]['x']
                    b = pt['placements']['delivered'][k]['near_bounce']
                    rows.append(dict(panel=panel,launch=r['launch'],leg=k,paid=r['paid'],
                        prefix=r['prefix'],depth=-b['ball'][1],lead=b['step']-w['t']-j,
                        raw=cold.estimate(x),online=online.estimate(x),frozen=old.estimate(x)))
                    batch.append((x,optical_target(ticks)))
            for x,y in batch:
                online.update(x,y)
                if panel<=1543:
                    old.update(x,y)
        earlier = {r['launch'] for r in rows if r['panel']<=1543}
        later = [r for r in rows if r['panel']>1543]
        assert earlier.isdisjoint(r['launch'] for r in later)
        result = {mode:grade(later,mode) for mode in ('raw','online','frozen')}
        print(j,result)
        reports[j] = dict(rows=rows,later=result)
    r = reports[6]['later']['online']
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),reports=reports,
                                   passed=bool(r['deep'] and 4*r['caught']>=3*r['deep'] and r['false']<=2)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
