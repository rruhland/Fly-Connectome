"""Condition a distribution of demonstrated swings on current posture and motor limits."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1006_stroke_transport as G
from .tt4_transfer_trial import _read, _write, _hash

T = G.T
ROOT = Path('artifacts/tt1007_conditional_swing')
PLAN = ROOT/'protocol.json'
ROLES = ('old_body','old_conditional','expanded_phase','expanded_body','expanded_conditional',
         'expanded_limits','expanded_mean','expanded_local')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert not _read(G.ROOT/'summary.json')['advance']
    source = [str(f) for t in (873,874,877,908,910,919,934,962)
              for f in sorted(ROOT.parent.glob(f'tt{t}_*/*.json.gz'))]
    lessons = [str(f) for t in (914,938,953) for f in sorted(ROOT.parent.glob(f'tt{t}_*/*.json.gz'))]
    files = [Path(__file__),G.PLAN,G.ROOT/'summary.json',T.TEST,T.TRAIN,T.FIXTURE,Path(T.__file__),
             Path(G.__file__),*map(Path,source+lessons)]
    held = _read(T.H.H.B.PLAN)['cases'][96:]
    files.extend(map(Path,held))
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,source=source,lessons=lessons,held=held,roles=ROLES,
        method='TT1006 traded six saves for six losses on the unusual TT969 set. '
            'Condition the entire demonstrated time series on the measured starting '
            'posture. Condition a local Gaussian using the observed optical and '
            'encoder differences, or weight by how much commanded reference travel '
            'would exceed the time left at the observed joint rate limit. Expand the '
            'library with previous mixed, right, left, high and low games, TT914, '
            'TT938 and TT953 paid repairs, removing exact duplicate public records. '
            'Use the same clock and scales as TT1006. Report ability of any of the '
            'nearest twelve individual demonstrations to save a mistake separately '
            'as an offline diagnostic. No rollout, search or future input at inference.',
        gate='For live use require >=4 net gains and <=3 spoiled successes with '
             'one readout. For further imitation require at least half the faults '
             'reachable by those individual donor motions. Report all controls.'))


def expand(p,rows,n,gain):
    held = {pt['card']['id'] for f in p['held'] for pt in _read(Path(f))['points']}
    found = {row[T.CUT].tobytes() for row in rows}
    extra = []
    def include(history,tape,start,launch):
        assert launch not in held
        v,m = T.record(history,tape,start,gain)
        key = v[T.CUT].tobytes()
        if key not in found and np.isfinite(v[T.CUT]).all() and G.VIEW(v[T.CUT,:6]) is not None:
            found.add(key)
            extra.append((v,m))
    for f in p['source']:
        g = _read(Path(f))
        for pt in g.get('points',[g.get('point')]):
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                if c['legal']:
                    include(w['pre']+w['ticks'],pt['actions'][w['t']:],len(w['pre']),pt['card']['id'])
    a = len(extra)
    for f in p['lessons']:
        z = _read(Path(f))
        if z['replay']['legal']:
            c = z['case']
            if 'job' in c:
                pt = T.H.A.episode(c['job'])
                assert pt['windows'][c['k']]['t']==z['t0']+c['lead']
                include(z['history'],z['tape'][c['lead']:],1+c['lead'],pt['card']['id'])
            else:
                include(z['history'],z['tape'],14,c['id'])
    print('added',a,len(extra)-a,flush=True)
    v,m = zip(*extra)
    return np.concatenate([rows,np.stack(v)]),np.r_[n,np.asarray(m)]


def blend(w,d):
    return np.einsum('i,ijk->jk',w,d)


def weights(d2):
    w = np.exp(-.5*(d2-d2.min()))
    return w/w.sum()


def conditional(diff,w,d):
    """Gaussian conditional mean with a diagonal observation variance."""
    center = w@diff
    x = diff-center
    lhs = x.T*w
    coef = w-center@np.linalg.solve(lhs@x+.15*np.eye(len(center)),lhs)
    return blend(coef,d)


class Library(G.Atlas):
    def __init__(self,rows,n,gain,stride):
        super().__init__(rows,n,gain)
        self.state,self.limit = rows[:,:,6:21],stride[:5]*.8

    def prepare(self,h):
        x = G.VIEW(h[-1,:6])
        q,prev,ref = h[-1,6:11],h[-2,6:11],h[-1,12:17]
        state = np.r_[q,q-prev,ref-q]
        dist,idx = self.tree.query(x/G.SCALE,k=48)
        diff = self.key[idx]-x
        phase = T.CUT+diff[:,0:1]
        seq = G.sample(self.drive[idx],phase+np.arange(T.N),self.n[idx])
        body = G.sample(self.state[idx],phase,self.n[idx])[:,0]
        match = (body-state)/np.repeat([.28,.065,.18],5)
        joint = np.column_stack((diff/G.SCALE,match))
        wb = weights(np.sum(joint**2,axis=1))
        wo = weights(dist**2)
        # Compare achieved reference positions in the demonstration near its
        # measured contact with the greatest motion possible at the rate cap.
        goal = self.state[idx,self.tick[idx]]
        need = abs(goal[:,:5]+goal[:,10:]-ref)/self.limit
        remaining = np.maximum(0,self.tick[idx,None]-phase)
        excess = np.maximum(0,need-remaining+1.)
        reach = weights(dist**2+np.sum(excess**2,axis=1))
        bodymean = blend(wb,seq)
        post = conditional(joint,wo,seq)
        opt = blend(wo,seq)
        feasible = blend(reach,seq)
        local = conditional(joint,wb,seq)
        return np.stack([opt,bodymean,post,feasible,(bodymean+post+feasible)/3,local]),seq[:12]


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    start = process_time()
    with np.load(T.TRAIN) as f:
        rows,n,gain,stride = f['rows'],f['n'],f['gain'],f['stride']
        inputs = _read(T.ROOT/'summary.json')
        assert inputs['files'][T.TRAIN.name]==_hash(T.TRAIN)
    old = Library(rows,n,gain,stride)
    rows,n = expand(p,rows,n,gain)
    new = Library(rows,n,gain,stride)
    with np.load(T.TEST) as f:
        batch = []
        for h in f['public']:
            first,_ = old.prepare(h)
            second,nearest = new.prepare(h)
            batch.append(np.concatenate((first[1:3],second,nearest)))
    prepared = process_time()-start
    print('prepared',len(n),prepared,flush=True)
    y,paid = T.evaluate(np.array(batch))
    assert int((y[:,0]==paid).sum())==inputs['agreement']
    y,individual = y[:,1:1+len(ROLES)],y[:,1+len(ROLES):]
    stats = G.summarize(y,paid)
    options = G.summarize(individual,paid)
    ok = [r for r,a,b in zip(ROLES,stats['saved'],stats['lost']) if a-b>=4 and b<=3]
    print(stats,ok,options,round(process_time()-start,2),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),roles=ROLES,examples=len(n),
        paid=paid.tolist(),awards=y.tolist(),stats=stats,individual=individual.tolist(),options=options,
        advance=ok,prep=prepared,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
