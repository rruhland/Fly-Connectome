"""Learn correction amplitude and expected benefit from physical practice."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import tt1680_intent as T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1681_gain')
PLAN = ROOT/'protocol.json'
A,D,P,M = T.A,T.D,T.P,T.M
ROLES = ['prior','fixed','frozen','online','shuffled']
GAINS = np.linspace(0.,2.,17)


def design():
    ROOT.mkdir()
    pins = _read(T.PLAN)['pins']
    for f in [Path(__file__),T.PLAN,T.ROOT/'summary.json']:
        pins[str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    _write(PLAN,dict(pins=pins,roles=ROLES,gains=GAINS.tolist(),
        method='After TT1680, keep the frozen schedule and delayed innovation. '
        'Use TT1430 paired continuous gain probes to regress local expected gain '
        'among wins and expected award difference. Act if predicted difference '
        'positive and TT1546 estimated fault above .5. Online shifts benefit '
        'estimate from chosen outcomes, adding only chosen successful amplitudes. '
        'Fixed always uses unit gain on the frozen benefit gate. Shuffled permutes '
        'practice context for both new readouts. Reuse all 92 later approaches. '
        'Historical development only, no untouched test or new rallies.',
        gate='Online earn at least two net with at most one displaced win. '
        'Beat fixed, frozen and shuffled on aggregate.'))


class Trust:
    def __init__(self,x,awards,role):
        self.x = x if role!='shuffled' else np.random.default_rng(1681).permutation(x)
        self.role = role
        self.rates = np.column_stack([awards[:,0],awards[:,1:].mean(axis=1)])
        self.weight = self.rates[:,1]
        self.mass = awards[:,1:]@GAINS/len(GAINS)
        k = np.exp(-np.sum((self.x[:,None]-self.x[None])**2,axis=2)/32)
        self.base = self.rates.mean(axis=0)
        self.w = np.linalg.solve(k+.35*np.eye(len(k)),self.rates-self.base)
        self.updates = []

    def predict(self,x):
        kernel = np.exp(-np.sum((self.x-x)**2,axis=1)/32)
        value = self.base+kernel@self.w
        mass = .25+kernel@self.mass
        weight = .25+kernel@self.weight
        for past,act,delta,gain in self.updates:
            local = np.exp(-np.sum((past-x)**2)/32)
            value[act] += local*delta
            if gain is not None:
                mass += local*gain
                weight += local
        return value,float(mass/weight) if self.role!='fixed' else 1.

    def observe(self,x,act,reward):
        if self.role=='online':
            values,gain = self.predict(x)
            self.updates.append((x.copy(),act,.35*(float(reward)-values[act]),
                                 gain if act and reward else None))


def report(rows):
    return dict(T.stats(rows),changed=np.sum([r['act'] for r in rows],axis=0).tolist(),
                revisions=sum(r['act'][2]!=r['act'][3] for r in rows))


def run(slot):
    start = process_time()
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    s = _read(T.ROOT/'summary.json')
    width,ridge = s['result']['choice']
    center = _read(T.PLAN)['center']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    with np.load(T.DATA) as f:
        train = tuple(f[k] for k in ('x','y','path'))
    mixed,rows = [],[]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for old,(panel,r,pt,w,c,l) in zip(s['mixed']+s['rows'],T.cases(m),strict=True):
            assert old['prefix']==r['prefix']
            tick = w['ticks'][6]
            x,y = A.key(w['ticks'][:7],center)
            sign = M.side(w['ticks'][0]['x'])
            intent = T.Intent(train,x,width)
            delta = intent.correct(y,ridge)-intent.schedule
            if panel=='mixed':
                gains = GAINS
            else:
                if not rows:
                    keys = np.array([v['obs'] for v in mixed])
                    labels = np.array([v['legal'] for v in mixed],float)
                    players = [Trust(keys,labels,role) for role in ROLES[1:]]
                predictions,gains = map(np.array,zip(*(model.predict(y) for model in players)))
                act = (predictions[:,1]>predictions[:,0])&(old['alert']>.5)
            paths = intent.schedule+gains[:,None,None]*delta
            moves = T.drive(M.fold(paths,sign,center),tick['ref'],m.limits)
            tape = D.tape(pt,w['t']+6)
            z = D.score(a,sim,c,l,np.concatenate([[tape],moves]))
            assert z['legal'][0]==r['paid'] and bool(z['approach'][0,18])==r['touched']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['exit'],rtol=0,atol=1.e-7)
            record = dict(prefix=r['prefix'],panel=panel,obs=y.tolist(),alert=old['alert'])
            if panel=='mixed':
                assert z['legal'][9]==old['legal'][5]
                mixed.append(dict(record,legal=z['legal'].tolist()))
            else:
                paid = z['legal'][[0]+[i+1 if v else 0 for i,v in enumerate(act)]]
                rows.append(dict(record,act=[False]+act.tolist(),gain=gains.tolist(),
                                 predictions=predictions.tolist(),legal=paid.tolist()))
                for model,v,b in zip(players,act,paid[1:],strict=True):
                    model.observe(y,int(v),b)
    total = report(rows)
    n = total['legal']
    ok = n[3]>=n[0]+2 and total['lost'][3]<=1 and n[3]>max(n[1],n[2],n[4])
    panels = {p:report([r for r in rows if r['panel']==p]) for p in T.PANELS}
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),mixed=mixed,rows=rows,total=total,
        panels=panels,passed=ok,cpu=process_time()-start))
    print(total,panels,ok)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
