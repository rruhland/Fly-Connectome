"""CL116. One local update per selected movement. Other actions stay hidden."""
from pathlib import Path
from time import process_time
import numpy as np
from .aim_memory import ROOT,old,prior,b,policy,_read,_write,digest

ROLES = ('carry','frozen','cold','reset','wins','faults','original','raised','clock')


def key(f,z):
    return np.array([z[10]/3.,f[1]/.1,abs(f[0])/.15])


class Observer:
    def __init__(self,role,x,y):
        self.role = role
        self.events = []
        if role not in ('cold','reset'):
            for k,labels in zip(x,y,strict=True):
                self.events.extend((k,a,v) for a,v in enumerate(labels))

    def predict(self,x):
        num,total = np.ones(2),np.full(2,2.)
        for k,a,v in self.events:
            weight = np.exp(-.5*np.sum((x-k)**2))
            num[a] += v*weight
            total[a] += weight
        p = num/total
        fixed = dict(original=0,raised=1,clock=int(x[0]<=22/3))
        return fixed.get(self.role,int(p[1]>p[0])),p.tolist()

    def observe(self,x,a,paid):
        if self.role=='carry' or self.role=='cold' or self.role==('wins' if paid else 'faults'):
            self.events.append((x,a,float(paid)))


def select(role,practice,x,y):
    keys,awards = practice
    mem = Observer(role,keys,awards.mean(2))
    def probe():
        indices = [mem.predict(t)[0] for t in keys]
        wins = awards[np.arange(len(indices)),indices]
        return dict(actions=indices,legal=int(wins[:,4].sum()),reliable=int(wins.all(1).sum()),
                    kept=np.flatnonzero(wins.all(1)).tolist())
    before = probe()
    choices,prob = [],[]
    for t,label in zip(x,y,strict=True):
        a,p = mem.predict(t)
        choices.append(a)
        prob.append(p)
        mem.observe(t,a,label[a,4])
    return dict(actions=choices,prob=prob,before=before,after=probe())


def load():
    earlier = prior.ROOT/'checks.json'
    source = old.g.ROOT/'results.json'
    files = {Path(__file__),source,earlier,policy.DATA}
    assert all(digest(k)==h for k,h in _read(earlier)['pins'].items())
    with np.load(prior.DATA) as f,np.load(b.DATA) as g,np.load(policy.DATA) as bank:
        former = set(g['launch'])|set(bank['launch'])
        training = np.stack([key(g['forecast'][i],z[0]) for i,z in zip(f['index'],f['values'],strict=True)])
        labels = f['win'][:,:,:2].transpose(0,2,1)
    stream = _read(source)['rows'][41:]
    order = [r['n'] for r in stream if r['single'][1]>1.04]
    assert not former.intersection(r['launch'] for r in stream)
    records,other = {},[]
    calls,cpu = 0,0.
    for panel in range(2):
        for slot in range(4):
            path = ROOT/f'shots-{panel}-{slot}.json'
            files.add(path)
            meta = _read(path)
            assert all(digest(k)==v for k,v in meta['pins'].items())
            cpu += meta['cpu']
            with np.load(old.ROOT/path.with_suffix('.npz').name) as src:
                other.extend(v[0] for n,v in zip(src['n'],src['survived'],strict=True) if n not in order)
            if not meta['n']:
                continue
            with np.load(path.with_suffix('.npz')) as f:
                calls += int(f['tested'].sum())
                for i,n in enumerate(f['n']):
                    assert n not in records
                    records[n] = (key(f['forecast'][i],f['values'][i,0]),f['survived'][i],f['launch'][i])
    assert sorted(order)==sorted(records) and len(records)==18 and len(other)==24
    x,y,launch = [np.stack(r) for r in zip(*(records[i] for i in order),strict=True)]
    np.testing.assert_array_equal(launch,[r['launch'] for r in stream if r['n'] in order])
    return (training,labels),x,y,np.array(order),np.stack(other),files,calls,cpu


def report():
    start = process_time()
    practice,x,y,ids,others,files,calls,cpu = load()
    wins = y[:,:,4]
    reliable = y.all(2)
    def compare(a,b):
        return dict(n=int(a.sum()),gained=ids[a&~b].tolist(),lost=ids[b&~a].tolist(),
                    retained=int((a&b).sum()),first5=int(a[:5].sum()),
                    panels=[int(a[ids<23].sum()),int(a[ids>=23].sum())])
    opportunity = {}
    roles = {k:select(k,practice,x,y) for k in ROLES}
    for name,values,offset in [('legal',wins,others[:,4]),('reliable',reliable,others.all(1))]:
        opportunity[name] = compare(values.any(1),values[:,0])
        chosen = {k:values[np.arange(len(ids)),r['actions']] for k,r in roles.items()}
        for k,r in roles.items():
            r[name] = dict(**compare(chosen[k],chosen['original']),all42=int(chosen[k].sum()+offset.sum()),
                           carry_vs=compare(chosen['carry'],chosen[k]))
    def beats(k):
        return all(roles['carry'][m]['n']>roles[k][m]['n'] for m in opportunity)
    result = roles['carry']
    room = all(len(v['gained'])>=2 for v in opportunity.values())
    revisit = set(result['before']['kept'])<=set(result['after']['kept'])
    retained = all(a>=b for a,b in zip(result['reliable']['panels'],roles['original']['reliable']['panels']))
    passed = room and revisit and retained and all(beats(k) for k in ('original','frozen','clock'))
    return dict(roles=roles,ids=ids.tolist(),opportunity=opportunity,room=room,advance=passed,
                beats_cold=beats('cold'),beats_restricted=beats('wins') and beats('faults'),
                cpu=cpu,calls=calls,analysis=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print({k:v for k,v in d.items() if k not in ('roles','pins')})
    for k,v in d['roles'].items():
        print(k,v['legal']['n'],v['reliable']['n'],v['reliable']['panels'],v['actions'])
