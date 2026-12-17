"""CL420. Read out pace and phase from contrastive practice on other launches."""
from pathlib import Path
from time import process_time
import numpy as np
from .motion_tempo_trials import ROOT,skill,digest,_read,_write
from . import motion_span_score as audit

ROLES = ('original','contrast','constant','wins','shuffled')


def kernel(a,b):
    dist = ((a[:,None]-b[None])**2).mean(2)
    return 1.+a@b.T/a.shape[1]+np.exp(-.5*dist)


def predict(x,y,f):
    mean = x.mean(0)
    scale = np.maximum(x.std(0),1.e-5)
    a,b = (x-mean)/scale,(f-mean)/scale
    def best(z,label):
        w = np.linalg.solve(kernel(z,z)+np.eye(len(z)),label)
        return np.argmax(kernel(b,z)@w,axis=1)
    keep = y.sum(1)>0.
    adv = y-y.mean(1,keepdims=True)
    return np.stack([np.zeros(len(f),int),best(a,adv),np.full(len(f),np.argmax(y.sum(0))),
        best(a[keep],y[keep]/y[keep].sum(1,keepdims=True)),
        best(np.random.default_rng(420).permutation(a),adv)],axis=1)


def test(train,held):
    y = np.array([[bool(v['side']) for v in r['outcomes']] for r in train],float)
    def inputs(rows):
        return np.array([r['q'] for r in rows])
    actions = predict(inputs(train),y,inputs(held))
    rows = [dict(id=r['id'],leg=r['leg'],outcomes=[r['outcomes'][i] for i in a],
                 encoders=np.array(r['encoders'])[a]) for r,a in zip(held,actions,strict=True)]
    return actions.tolist(),rows


def report():
    start = process_time()
    files = {Path(__file__),Path(audit.__file__),Path(skill.__file__),ROOT/'TRANSFER.md',ROOT/'results.json'}
    assert _read(ROOT/'results.json')['decision']['advance']
    groups = [[],[]]
    for slot in range(4):
        p = ROOT/f'case-{slot}.json.gz'
        files.add(p)
        d = _read(p)
        assert all(digest(k)==v for k,v in d['pins'].items())
        groups[slot//2].extend(d['rows'])
    assert {r['id'] for r in groups[0]}.isdisjoint(r['id'] for r in groups[1])
    actions,rows = zip(*(test(groups[1-i],groups[i]) for i in range(2)))
    panels = {k:audit.evaluate(r,ROLES,{}) for k,r in zip(('A','B','total'),[*rows,rows[0]+rows[1]])}
    v = panels['total']
    better = all(v['contrast'][m]>max(v['original'][m],v['constant'][m]) for m in ('legal','stable'))
    advance = better and all(g['contrast']['legal']>=g['original']['legal'] for g in panels.values())
    return dict(actions=actions,roles=ROLES,settings=skill.SETTINGS,panels=panels,advance=advance,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'transfer.json',d)
    for g in d['panels'].values():
        print({k:(v['legal'],v['stable'],len(v['saves']),len(v['displaced'])) for k,v in g.items()})
    print(d['advance'],d['cpu'])
