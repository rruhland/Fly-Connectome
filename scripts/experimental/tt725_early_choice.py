"""Learn a shared movement decision before seeing the outcome or later ball readings."""
from pathlib import Path
import sys

import numpy as np

from . import tt724_opening_lessons as T
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt725_early_choice')
PLAN = ROOT/'protocol.json'
NAMES = ('x','y','z','vx','vy','vz','time','width','height','absolute_width','absolute_vx',
         'base','shoulder','elbow','pitch','roll')
ROLES = ('drive','fixed','frozen','carry','reset','shuffled')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    files = [Path(__file__),Path(T.__file__),T.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Learn a single split reading the first visual cue. Both sides choose one of 17 '
        'preparations. Compare always driving and the best constant preparation. Optimize paired '
        'legal gain, charge 1.25 for each spoiled prior success and a quarter return per nonzero '
        'leaf. Require 8 examples per leaf. Break ties by total clipped practice cost, then action '
        'index. Train on all 48 TT719 practice openings. On the two TT712 opening panels in order '
        'evaluate the frozen choice, carried update after each example, empty reset and a fixed '
        'tree on shuffled initial associations. Every decision precedes revealing all teaching '
        'outcomes on that arrival. This measures transfer in teacher-supported practice only, '
        'not online game scores. No live recomputation of TT553 under treatment.',
        gate='Carry must return >=4 net over drive, <=2 lost, and exceed reset, constant and shuffled '
        'on 48 further arrivals. Require the frozen method to gain >=3 net with <=2 losses to '
        'attempt live TT723-style reproduction on changed openings. Do not tune on these openings.'))


def inputs(h):
    x = np.array(h[14]['x'])
    t = (-1.53-x[1])/x[4]
    width = x[0]+t*x[3]
    return np.r_[x,t,width,x[2]+t*x[5]-4.905*t*t,abs(width),abs(x[3]),h[14]['q'][:5]]


def score(z):
    cost,legal = z[:,:,0],z[:,:,1]
    paid = legal[:,0]
    gain = legal-paid[:,None]
    value = gain+.25*np.minimum(gain,0.)
    # Tie break only, too small to offset a quarter-return difference.
    return value-.00001*np.clip(cost,-5,15)


def leaf(values):
    total = values.sum(axis=0)
    total[1:] -= .25
    j = int(np.argmax(total))
    return float(total[j]),j


def learn(x,z,constant=False):
    values = score(z)
    best,j = leaf(values)
    policy = dict(index=0,threshold=0.,actions=[j,j])
    if constant:
        return policy
    for k in range(x.shape[1]):
        order = np.argsort(x[:,k],kind='stable')
        a = x[order,k]
        y = values[order]
        for i in range(8,len(x)-7):
            if a[i-1]==a[i]:
                continue
            l,u = leaf(y[:i])
            r,v = leaf(y[i:])
            if l+r>best+1.e-9:
                best = l+r
                policy = dict(index=k,threshold=float((a[i-1]+a[i])/2),actions=[u,v])
    return policy


def choose(p,x):
    return p['actions'][int(x[p['index']]>p['threshold'])]


def count(z,actions):
    legal = z[:,:,1].astype(bool)
    paid = legal[np.arange(len(legal)),actions]
    return dict(legal=int(sum(paid)),saves=int(sum(paid&~legal[:,0])),lost=int(sum(~paid&legal[:,0])),
                changed=int(np.count_nonzero(actions)),actions=actions)


def run():
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    src = T.ROOT/'summary.json'
    z = _read(src)
    assert z['advance'] and z['protocol']==_hash(T.PLAN)
    rows = [v for k in T.PANELS for v in z['tables'][k]]
    data = [r for k in T.PANELS for r in T.material(k)]
    assert [r['arrival'] for r in rows]==[r['arrival'] for r in data]
    x = np.stack([inputs(r['h'][:15]) for r in data])
    y = np.array([v['grades'] for v in rows])
    initial = learn(x[:48],y[:48])
    fixed = learn(x[:48],y[:48],True)
    shuffled = learn(x[:48],np.random.default_rng(725).permutation(y[:48]))
    actions = {k:[] for k in ROLES}
    for i in range(48,96):
        options = [0,choose(fixed,x[i]),choose(initial,x[i]),choose(learn(x[:i],y[:i]),x[i]),
                   choose(learn(x[48:i],y[48:i]),x[i]),choose(shuffled,x[i])]
        for k,a in zip(ROLES,options,strict=True):
            actions[k].append(a)
    scores = {k:count(y[48:],v) for k,v in actions.items()}
    c,f,b = [scores[k] for k in ('carry','frozen','drive')]
    carry = c['legal']>=b['legal']+4 and c['lost']<=2 and all(c['legal']>scores[k]['legal'] for k in ('reset','fixed','shuffled'))
    frozen = f['legal']>=b['legal']+3 and f['lost']<=2
    result = dict(protocol=_hash(PLAN),source=_hash(src),scores=scores,carry=carry,frozen=frozen,
                  tree=initial,fixed=fixed,shuffled=shuffled,feature=NAMES[initial['index']],
                  practice=count(y[:48],[choose(initial,xi) for xi in x[:48]]))
    print(initial,result['feature'],result['practice']['legal'],carry,frozen)
    print({k:[v['legal'],v['saves'],v['lost'],v['changed']] for k,v in scores.items()})
    _write(ROOT/'summary.json',result)


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
