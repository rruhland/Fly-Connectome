"""Learn a conservative distribution over whole skills from matched practice."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.special import softmax
from . import tt781_induced_flights as V
from .tt4_transfer_trial import _read,_write,_hash

D,C = V.D,V.C
ROOT = Path('artifacts/tt785_contextual_skills')
PLAN = ROOT/'protocol.json'
ROLES = ('original','half_speed','pooled','anchored','rescues')
PRIOR = np.array([.32,.17,.17,.17,.17])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(V.__file__),Path(D.__file__),D.PLAN,V.PLAN,D.ROOT/'summary.json',
             V.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Same TT780 and TT781 matched practice on 213 lagged ordinary shots. '
        'Conditional on reaching ordinary mode only. No forecast or TT778-informed '
        'controller. Observe five scores only after predicting for every member of the '
        'current game. Pay 1 for legal plus up to .15 for predicted depth minus width. '
        'Tilt a categorical prior by rewards with mean KL capped at .10 nats over '
        'the curriculum observed so far. Fit the resulting probabilities by ridge on '
        'public cue features and use the modal movement. TT754 then TT775 prequential, '
        'then revisit TT754. Compare reset between cohorts, no placement bonus, balanced '
        'prior, shuffled reward vectors within each game and locked after TT754. Outcomes '
        'have already been examined for possible recoveries. No live inference.',
        gate='Advance if >=3 net later, <=2 losses, beats reset and shuffled by >=2 '
        'on later block, no lower earlier net on repeat and >=2 additional physical '
        'faults rescued in rehearsal. Compare legal only. Stop before new scoring if missed.'))


def context(w):
    v = w['ticks'][0]
    x = np.array(v['x'])
    q = np.array(v['q'][:5])
    lag = (np.array(v['ref'][:5])-q)/.18
    rate = (q-np.array(w['pre'][-1]['q'][:5]))/.05
    t = (-1.53-x[1])/x[4]
    width = (x[0]+x[3]*t)/.30
    optical = np.array([width,abs(width),x[3],x[3]*width,(x[4]+4.)/.7,x[5]/2.,(60*t-15)/3])
    return np.r_[1.,optical,lag,rate,np.linalg.norm(lag),lag*width]


def dataset():
    a,b = [_read(m.ROOT/'summary.json')['rows'] for m in (D,V)]
    data = []
    for panel in ('closing','carry'):
        for i in range(24):
            g = C.resolve('carry',i)[1] if panel=='carry' else _read(C.P.ROOT/f'frozen-{i:02}.json.gz')
            group = []
            for y,z in zip(a,b,strict=True):
                if y['panel']!=panel or y['game']!=i:
                    continue
                assert all(y[k]==z[k] for k in y if k!='grades')
                assert y['grades'][0]==z['grades'][0]
                w = g['points'][y['j']]['windows'][y['k']]
                grades = np.array([y['grades'][0],y['grades'][2],*z['grades'][1:4]])
                group.append((context(w),grades[:,1],grades[:,2],y['paid']))
            data.append(group)
    assert sum(map(len,data))==len(a)==213
    return data


def tilt(r,p):
    lo,hi = .001,100.
    for _ in range(24):
        eta = (lo+hi)/2
        z = softmax(np.log(p)+r/eta,axis=1)
        kl = np.mean(np.sum(z*(np.log(np.maximum(z,1e-200))-np.log(p)),axis=1))
        if kl>.10:
            lo = eta
        else:
            hi = eta
    return softmax(np.log(p)+r/hi,axis=1)


class Skill:
    def __init__(self,role):
        self.prior = np.full(5,.2) if role=='balanced' else PRIOR
        self.role = role
        self.coef = None
        self.inputs,self.rewards = [],[]
        self.rng = np.random.default_rng(785)

    def act(self,x):
        if self.coef is None:
            return 0
        return int(np.argmax(self.prior+x@self.coef))

    def practice(self,group):
        if not group:
            return
        x,y,d,_ = map(np.array,zip(*group))
        r = y*(1.+(0 if self.role=='legal' else .15)*np.clip(d,0.,1.))
        if self.role=='shuffle':
            r = self.rng.permutation(r)
        self.inputs.extend(x)
        self.rewards.extend(r)
        a = np.stack(self.inputs)
        target = tilt(np.stack(self.rewards),self.prior)-self.prior
        self.coef = np.linalg.solve(a.T@a+4.*np.eye(a.shape[1]),a.T@target)


def score(out):
    return dict(n=len(out),changed=sum(j!=0 for j,b,v,p in out),wins=sum(v for j,b,v,p in out),
                old=sum(b for j,b,v,p in out),gain=sum(v and not b for j,b,v,p in out),
                loss=sum(b and not v for j,b,v,p in out),original_faults=sum(v and not b and not p for j,b,v,p in out))


def course(role,data):
    s = Skill(role)
    results = []
    for block,groups in enumerate((data[:24],data[24:],data[:24])):
        if role=='reset' and block==1:
            s = Skill(role)
        out = []
        for group in groups:
            for x,y,d,p in group:
                j = s.act(x)
                out.append((j,bool(y[0]),bool(y[j]),p))
            if block==0 or (block==1 and role!='locked'):
                s.practice(group)
        results.append(dict(score(out),actions=[v[0] for v in out]))
    return results


def run():
    for f in (PLAN,D.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(f)['pins'].items())
    start = process_time()
    data = dataset()
    out = {role:course(role,data) for role in ('carry','reset','legal','balanced','shuffle','locked')}
    a,b,c = out['carry']
    ok = (b['wins']>=b['old']+3 and b['loss']<=2 and
          b['wins']>=2+max(out[r][1]['wins'] for r in ('reset','shuffle')) and c['wins']>=a['wins']
          and b['original_faults']>=2)
    print({k:[(v['changed'],v['wins'],v['gain'],v['loss']) for v in r] for k,r in out.items()},ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),out=out,roles=ROLES,advance=ok,cpu=process_time()-start))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
