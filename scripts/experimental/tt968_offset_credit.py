"""Learn opposite corrections at the two extremes of a predicted contact offset."""
from pathlib import Path
import sys
import numpy as np
from . import tt966_pitch_transfer as V
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt968_offset_credit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(V.PLAN)['pins']
    files = [Path(__file__),Path(__file__).with_name('tt966_run.py'),V.PLAN,V.ROOT/'summary.json']
    s = _read(V.ROOT/'summary.json')
    assert s['agree']==109 and not s['advance']
    for i,h in enumerate(s['files']):
        f = V.path(i)
        assert _hash(f)==h
        files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,
        method='TT966 exploratory finding. Predicted vertical offset '
        'differed for braking gains and pitch gains. Learn two extreme '
        'regions from earlier awards where one action helps at low '
        'offsets and another at high offsets. Allocate either movement '
        'to either side. Keep ordinary in the middle. Score +1 per gain '
        'and -2 per lost win. At least two net points per region. '
        'Ties prefer fewer interventions. Report fit, chronological '
        'before each launch and leave-one-launch-out. All actions '
        'are available after a training launch only. Training inputs '
        'already inspected, so require another course before promotion.',
        gate='Fit >=5 net and no opening loss. Held launch >=3 net, '
        '<=1 loss and no lost opening. Sequential net nonnegative. '
        'If passed test on different launches with real feedback. '
        'Stop on failure, no alternate offsets or threshold tuning.'))


def fit(rows):
    if not rows:
        return []
    values = np.array([r['z'][3] for r in rows])
    y = np.array([r['legal'] for r in rows])
    policies = []
    for direction in (-1,1):
        order = np.argsort(direction*values)[::-1]
        x = direction*values[order]
        diff = y[order,1:3]-y[order,:1]
        score = np.cumsum(diff+np.minimum(diff,0),axis=0)
        best = (1,0,0,0.)
        for i in range(len(order)):
            if x[i]<=0:
                break
            if i+1<len(x) and x[i]==x[i+1]:
                continue
            cutoff = (x[i]+max(0.,x[i+1] if i+1<len(x) else 0.))/2
            for a in range(2):
                best = max(best,(int(score[i,a]),-i-1,-a-1,float(cutoff)))
        if best[0]>=2:
            policies.append([direction,best[-1],-best[2]])
    return policies


def act(policy,offset):
    return next((a for sign,t,a in policy if sign*offset>t),0)


def evaluate(groups,mode):
    rows = []
    for i,group in enumerate(groups):
        train = groups if mode=='fit' else groups[:i] if mode=='online' else groups[:i]+groups[i+1:]
        policy = fit(sum(train,[]))
        for r in group:
            a = act(policy,r['z'][3])
            y = r['legal']
            rows.append([i,r['j'],r['k'],a,y[0],y[a]])
    return dict(rows=rows,net=sum(v-u for *_,u,v in rows),lost=sum(v<u for *_,u,v in rows),
        opening=sum(r[2]==0 and r[-1]<r[-2] for r in rows),uses=sum(r[3]!=0 for r in rows))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    groups = [_read(V.path(i))['rows'] for i in range(24)]
    policy = fit(sum(groups,[]))
    stats = {k:evaluate(groups,k) for k in ('fit','online','held')}
    a,b,c = stats.values()
    ok = a['net']>=5 and not a['opening'] and c['net']>=3 and c['lost']<=1 and not c['opening'] and b['net']>=0
    print(policy,[(k,z['net'],z['lost'],z['opening'],z['uses']) for k,z in stats.items()],ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,policy=policy,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
