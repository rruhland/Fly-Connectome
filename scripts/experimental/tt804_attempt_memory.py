"""Remember the signed award of the actually attempted movement near the rim."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt803_intercept_response as R
from .tt4_transfer_trial import _read,_write,_hash

F = R.T.F
ROOT = Path('artifacts/tt804_attempt_memory')
PLAN = ROOT/'protocol.json'
ROLES = ('same','always','physical','reset','paid','fault','locked','carry')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(R.ROOT/'summary.json')['choice'] is None
    files = [Path(__file__),Path(R.__file__),Path(F.__file__),R.PLAN,R.ROOT/'summary.json',
             F.PLAN,F.ROOT/'rows.json.gz',F.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical first attempts on all TT803 approaches in game order. Gains '
        'clustered on short and wide shots and several losses had a normal projected '
        'range. Learn separate kernel estimates of legal probability per chosen action '
        'from only that movement and its binary award. Public radius, ballistic range and '
        'absolute width. Change if coupled exceeds unchanged by .08. Control rule '
        'uses depth <2.35 or width >.30 m. Rehearsal replaces both outcomes, including '
        'unchanged. Original trajectories held fixed. Historical grades have been seen.',
        gate='On TT783 plus TT786 first attempts require >=5 net gains, <=2 losses, '
        '>=2 real lateral failures restored also in rehearsal, no opening loss, ahead '
        'of reset and both one-label learners. Compare static rules. Consider the '
        'physical comparator separately on the same gain, loss and coverage criteria '
        'if the learned rule fails. Do not retune on these grades.'))


def key(radius,depth,width):
    return [float(radius/15.),float((depth-2.65)/.25),float(abs(width)/.12)]


class Memory:
    def __init__(self,items=()):
        self.items = list(items)

    def predict(self,u):
        if not self.items:
            return False
        x = np.array(self.items)
        w = np.exp(-.5*((x[:,:3]-u)**2).sum(1))
        n = np.bincount(x[:,3].astype(int),w,minlength=2)
        y = np.bincount(x[:,3].astype(int),w*x[:,4],minlength=2)
        p = (1+y)/(2+n)
        return bool(p[1]>p[0]+.08)

    def update(self,u,action,paid):
        self.items.append([*u,int(action),int(paid)])


def physical(depth,width):
    return bool(depth<2.35 or abs(width)>.30)


def index(r):
    return tuple(r[k] for k in ('panel','i','j','k'))


def score(rows):
    y = np.array([r['wins'] for r in rows],bool)
    lost = y[:,:1]&~y
    saved = ~y[:,:1]&y
    side = np.array([v['lateral'] and not v['paid'] for v in rows])[:,None]
    first = np.array([v['first'] for v in rows])[:,None]
    return dict(n=len(rows),legal=y.sum(0).tolist(),saved=saved.sum(0).tolist(),
        lost=lost.sum(0).tolist(),lateral=(saved&side).sum(0).tolist(),
        opening=(lost&first).sum(0).tolist(),actions=np.array([r['actions'] for r in rows]).sum(0).tolist())


def replay(data,features):
    models = {k:Memory() for k in ROLES}
    last = None
    for row in data:
        r = row.copy()
        radius,_,depth,width,*_ = features[index(r)]
        if last!=index(r)[:2]:
            last = index(r)[:2]
            models['reset'] = Memory()
        u = key(radius,depth,width)
        actions = [False,True,physical(depth,width)]+[models[k].predict(u) for k in ROLES[3:]]
        y = r.pop('grades')
        wins = [bool(y[int(action)][1]) for action in actions]
        for k,a,b in zip(ROLES,actions,wins,strict=True):
            if (k in ROLES[:3] or (k=='paid' and not b) or (k=='fault' and b) or
                (k=='locked' and r['panel']!=R.E.PANELS[0])):
                continue
            models[k].update(u,a,b)
        yield dict(r,u=u,actions=actions,wins=wins)


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    start = process_time()
    features = {index(r):r['x'] for r in _read(F.ROOT/'rows.json.gz')}
    data = _read(R.ROOT/'summary.json')['rows']
    assert list(map(index,data))==sorted(map(index,data))
    rows = list(replay(data,features))
    panels = {k:score([r for r in rows if r['panel']==k]) for k in R.E.PANELS}
    s = score([v for v in rows if v['panel']!=R.E.PANELS[0]])
    def gate(i):
        return (s['legal'][i]>=s['legal'][0]+5 and s['lost'][i]<=2 and
                s['lateral'][i]>=2 and not s['opening'][i])
    carry = gate(7) and s['legal'][7]>max(s['legal'][3:6])
    fixed = gate(2)
    print(s,carry,fixed)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,held=s,panels=panels,
        carry=carry,fixed=fixed,rows=rows,seconds=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
