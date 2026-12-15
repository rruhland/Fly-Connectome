"""CL090. A shared linear readout for transfer, trained on earlier native practice."""
from pathlib import Path
import numpy as np
from . import drive_recall as job,switched_access_score as prior
from .drive_recall import ROOT,_read,_write,digest

ROLES = ('original','nearest','travel','global','frozen','online','cold','reset','wins','faults')


def encode(features):
    # Within-query differences between motor memories are available pre-action.
    x = features-features.mean(1,keepdims=True)
    return np.clip(x/np.maximum(features.std(axis=1,keepdims=True),1.e-5),-4.,4.)


class Learner:
    def __init__(self,width):
        self.A = 4.*np.eye(width)
        self.b = np.zeros(width)

    def update(self,x,reward):
        x = np.atleast_2d(x)
        self.A += x.T@x/len(x)
        self.b += x.T@(np.atleast_1d(reward).astype(float)-.5)/len(x)

    def choose(self,x,nearest):
        if not self.b.any():
            return nearest
        return int(np.argmax(x@np.linalg.solve(self.A,self.b)))


def play(role,practice,test):
    train = encode(practice['features'])
    x = encode(test['features'])
    base = Learner(x.shape[-1])
    reward = practice['survived'][:,1:,4]
    if role in ('online','wins','faults','frozen','reset'):
        for query,y in zip(train,reward,strict=True):
            base.update(query,y)
    choices = []
    for i,query in enumerate(x):
        nearest = int(test['dist'][i].argmin())
        if role=='original':
            j = -1
        elif role=='nearest':
            j = nearest
        elif role=='travel':
            j = int(test['travel'][i].argmin())
        elif role=='global':
            j = int(reward.sum(0).argmax())
        else:
            j = base.choose(query,nearest)
        choices.append(j+1)
        y = bool(test['survived'][i,j+1,4])
        if (role in ('cold','online') or role=='faults' and not y or role=='wins' and y):
            base.update(query[j],y)
    return np.array(choices)


def load(files,panel):
    records = []
    cpu = 0.
    for slot in range(4 if panel>1 else 1):
        meta = ROOT/f'shots-{panel}-{slot}.json'
        files.add(meta)
        doc = _read(meta)
        assert all(digest(k)==h for k,h in doc['pins'].items())
        cpu += doc['cpu']
        with np.load(meta.with_suffix('.npz')) as f:
            records.append(dict(f))
    rows = {k:np.concatenate([d[k] for d in records]) for k in records[0]}
    if panel==3:
        _,slot,i,j,k = rows['index'].T
        order = np.lexsort((k,j,slot,i))
        rows = {k:v[order] for k,v in rows.items()}
    return rows,cpu


def combine(a,b):
    return {k:np.concatenate((v,b[k])) for k,v in a.items()}


def scores(mask,y,choice):
    outcome = y[np.arange(len(mask)),choice]
    return dict(total=int(outcome[mask].sum()),gained=np.flatnonzero(mask&outcome&~y[:,0]).tolist(),
                lost=np.flatnonzero(mask&~outcome&y[:,0]).tolist())


def assess(panel,metrics,choices):
    groups = {}
    for label,m in (('both',panel>=0),('cl087',panel==0),('cl088',panel==1)):
        summary = {}
        for k,y in metrics.items():
            summary[k] = {name:scores(m,y,c) for name,c in choices.items()}
            summary[k]['any'] = scores(m,y,1+np.argmax(y[:,1:],axis=1))
        groups[label] = summary
    ample = all(len(groups[k]['all_nine']['any']['gained'])>=3 for k in ('cl087','cl088'))
    def ahead(role,ref):
        def diff(k,label):
            s = groups[k][label]
            return s[role]['total']-s[ref]['total']
        return (all(diff(k,'stable')>0 for k in ('cl087','cl088')) and
                diff('both','stable')>=3 and diff('both','legal')>=0)
    advance = [r for r in ('online','frozen','cold') if ample and all(ahead(r,k) for k in ('nearest','original'))]
    stable = groups['both']['stable']
    update = all(stable['online']['total']>=stable[k]['total']+2 for k in ('frozen','wins','faults'))
    return groups,dict(coverage=ample,advance=advance,update=update)


def report():
    files = {Path(__file__),Path(prior.__file__),job.policy.DATA}
    data,times = zip(*(load(files,k) for k in range(4)),strict=True)
    practice,test = combine(*data[:2]),combine(*data[2:])
    assert len(practice['index'])==len(test['index'])==18
    with np.load(job.policy.DATA) as f:
        assert set(f['launch']).isdisjoint(np.r_[practice['launch'],test['launch']])
        assert set(practice['launch']).isdisjoint(test['launch'])
        j = np.flatnonzero(f['active'])
        nearest = practice['dist'].argmin(1)+1
        np.testing.assert_array_equal(practice['survived'][np.arange(18),nearest,4],f['win'][j,2])
        np.testing.assert_array_equal(practice['survived'][:,0,4],f['win'][j,0])
    raw,_,_ = prior.load()
    m = raw['original']&(raw['forecast'][:,1]>1.04)
    actual = {tuple(k):v for k,v in zip(raw['index'][m],raw['survived'][m],strict=True)}
    assert len(actual)==18
    np.testing.assert_array_equal(test['survived'][:,0],[actual[tuple(k)] for k in test['index']])
    for d in (practice,test):
        assert np.isfinite(d['features']).all()
        y = d['survived']
        assert np.all(d['tested'][:,:,[0,8]]==y[:,:,4:5])
        assert np.all(d['tested'][:,:,[1,2,3,5,6,7]]==y[:,:,[0,4,8]].all(2,keepdims=True))
        assert not np.any(y&~d['tested'])
    choices = {role:play(role,practice,test) for role in ROLES}
    np.testing.assert_array_equal(choices['reset'],choices['frozen'])
    y = test['survived']
    metrics = dict(contact=test['approach'][:,:,18]==1.,legal=y[:,:,4],
                   stable=y[:,:,[0,4,8]].all(2),all_nine=y.all(2))
    groups,criteria = assess(test['index'][:,0],metrics,choices)
    return dict(groups=groups,criteria=criteria,choices={k:v.tolist() for k,v in choices.items()},
                indices=test['index'].tolist(),launch=test['launch'].tolist(),
                active=test['amount'].tolist(),cpu=sum(times),trials=sum(int(d['tested'].sum()) for d in data),
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['criteria'],r['cpu'],r['trials'])
    for role in (*ROLES,'any'):
        print(role,*[[m[role]['total'] for m in g.values()] for g in r['groups'].values()])
