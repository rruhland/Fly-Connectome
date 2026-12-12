"""Can the four verified early rescues become reusable skills on other launches?"""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1473_unified_wings as C, tt1471_new_recoveries as G, tt1454_practice_value as V
from .tt4_transfer_trial import _hash,_read,_write
A,D,P = G.A,C.D,C.P
ROOT = Path('artifacts/tt1474_transfer_credit')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'skills.npz'


def build(rows,center):
    saved = _read(G.ROOT/'summary.json')['rows']
    with np.load(A.BANK) as f:
        bank = dict(f)
    anchors,paths = [],[]
    for r in saved:
        assert r['legal']
        t = rows[r['prefix']]
        u,idx = A.targets(t,center,bank)
        anchors.append(A.key(t,center))
        paths.append(A.fold(u[r['action']-1],A.side(t['x']),center))
    return dict(anchors=np.array(anchors),paths=np.array(paths))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    center = _read(A.PLAN)['center']
    cases = p['rows']
    ids = {r['launch'] for r in _read(G.ROOT/'summary.json')['rows']}
    ticks,releases = {},{}
    for r in cases:
        pt = D.read(Path(r['f']))['points'][r['j']]
        releases[r['prefix']] = A.M.A.finger(pt['shot'])
        ticks[r['prefix']] = pt['windows'][r['k']]['ticks'][0]
    practice = {releases[r['prefix']] for r in cases if r['launch'] in ids}
    for r in cases:
        r['release'] = releases[r['prefix']]
        r['train'] = r['launch'] in ids or r['release'] in practice
    assert sum(r['train'] for r in cases)==18
    assert not set(_read(A.PLAN)['launches']) & {r['launch'] for r in cases}
    np.savez_compressed(DATA,**build(ticks,center))
    files = [Path(m.__file__) for m in (C,A,D,G,V,P,P.E)]
    files += [Path(__file__),DATA,G.ROOT/'summary.json',G.PLAN,A.PLAN,A.BANK,C.PLAN,C.DATA,
              C.ROOT/'summary.json',V.ROOT/'summary.json',V.BANK]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
         cases=cases,center=center,method='Export four TT1471 winning reference trajectories. '
         'Reflect by onset side and track with public rate limits. Rehearse all four and '
         'ordinary on 18 contexts from their four source launches. Evaluate on 54 contexts '
         'from other launch IDs and release fingerprints in TT1473 order. At every onset '
         'read the mean legal return for each skill weighted by Gaussian camera and body '
         'similarity with width 2 TT1453 units. One neutral observation per action with '
         'legal probability 1/3. Keep incumbent if its estimated deficit is <=0.08. '
         'Update only the chosen motor with its own legal outcome. Compare prior, frozen, '
         'cold, shuffled practice outcomes within each case, nearest TT1471 success '
         'and simple nearest old win. Include mean and eight nearest prior wins and '
         'failures in the practice record for a separate exploration study. '
         'Independent matched historical opportunities. Continuing memory can see '
         'earlier shots of the same launch. No live streak claim.',
         gate='On other launches seek >=3 net extra wins over ordinary, at most two '
         'lost and improvement over cold and shuffled to pursue. Compare with frozen '
         'separately. Abandon this set if the union with ordinary recovers fewer than '
         'a quarter of the 36 faults.'))


class Credit:
    def __init__(self):
        self.h = []

    def add(self,x,k,y):
        self.h.append((x,k,float(y)))

    def choose(self,x):
        n = np.ones(5)
        v = n/3.
        for z,k,y in self.h:
            w = np.exp(-np.sum((x-z)**2)/8.)
            n[k] += w
            v[k] += w*y
        prob = v/n
        prob[0] += .08
        return int(prob.argmax())


def actions(t,limits,center,fixed,bank,old):
    p = A.fold(fixed['paths'],A.side(t['x']),center)
    mean = A.targets(t,center,old)[0][:1]
    idx = V.choose(bank,t,center,0)[[0,2]].ravel()
    near = A.fold(bank['path'][idx],A.side(t['x']),center)
    return A.drive(t,np.concatenate([p,mean,near]),limits)


def evaluate(rows,anchors):
    roles = ['prior','online','frozen','cold','shuffled','nearest_rescue','nearest_old']
    online,frozen,cold,shuffle = [Credit() for _ in range(4)]
    rng = np.random.default_rng(14741212)
    for r in rows:
        if not r['train']:
            continue
        x = np.array(r['feature'])
        y = r['legal'][:5]
        fake = rng.permutation(y)
        for k in range(5):
            for b in [online,frozen]:
                b.add(x,k,y[k])
            shuffle.add(x,k,fake[k])
    test = [r for r in rows if not r['train']]
    choices = []
    for r in test:
        x = np.array(r['feature'])
        k = int(np.sum((x-anchors)**2,axis=1).argmin())+1
        picks = [0,online.choose(x),frozen.choose(x),cold.choose(x),shuffle.choose(x),k,6]
        for b,j in zip([online,cold,shuffle],[picks[1],picks[3],picks[4]],strict=True):
            b.add(x,j,r['legal'][j])
        choices.append(picks)
    y = np.array([r['legal'] for r in test])
    v = np.take_along_axis(y,np.array(choices),axis=1)
    won = v.sum(0)
    lost = (~v&v[:,:1]).sum(0)
    union = int(y[:,:5].any(1).sum())
    return dict(roles=roles,legal=won.tolist(),lost=lost.tolist(),saved=(v&~v[:,:1]).sum(0).tolist(),
        union=union,by_skill=y[:,:5].sum(0).tolist(),choices=choices,
        passed=bool(union>=won[0]+9 and won[1]>=won[0]+3 and lost[1]<=2 and won[1]>max(won[3:5])))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for src in (p,_read(C.PLAN)) for f,h in src['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    fixed,bank,old = [dict(np.load(f)) for f in (DATA,V.BANK,A.BANK)]
    prior = {r['prefix']:r for r in _read(V.ROOT/'summary.json')['rows']}
    saved = {r['prefix']:i+1 for i,r in enumerate(_read(G.ROOT/'summary.json')['rows'])}
    rows = []
    start = process_time()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(s,case) in enumerate(zip(C.load(m),p['cases'],strict=True)):
            r,pt,w,c,latch = s
            assert case['prefix']==r['prefix']
            C.check(a,sim,*s)
            t = w['ticks'][0]
            u = actions(t,m.limits,p['center'],fixed,bank,old)
            out = D.score(a,sim,c,latch,u)
            y = [r['paid']]+out['legal'].tolist()
            if r['prefix'] in prior:
                z = prior[r['prefix']]['legal']
                assert y[6:]==z[0]+z[2]
            if r['prefix'] in saved:
                assert y[saved[r['prefix']]]
            rows.append(dict(**case,feature=A.key(t,p['center']).tolist(),legal=y,
                       contact=(out['approach'][:,18]>0).tolist(),exit=out['exit'][:,2:5].tolist()))
            if i%10==0:
                print(i,round(process_time()-start,2),flush=True)
    s = evaluate(rows,fixed['anchors'])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),cpu=process_time()-start,rows=rows,stats=s))
    print({k:v for k,v in s.items() if k!='choices'})


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
