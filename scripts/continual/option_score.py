"""CL292. Assess opportunity and selection versus execution interference."""
from pathlib import Path
import numpy as np
from . import option_trials as trial
from .option_trials import ROOT,digest,_read,_write


def counts(values):
    a = np.array(values)
    return dict(rank=a.sum(0).tolist(),available=np.maximum.accumulate(a,axis=1).sum(0).tolist())


def summary(rows,i):
    hits,legal,stable,alternate,pairs = [],[],[],[],[]
    for row in rows:
        v,w = row['states'][i],row['states'][1-i]
        ix = v['rank']
        b = w['rank'][0]
        y = np.array(v['award'])
        hits.append(np.array(v['hit'])[ix])
        legal.append(y[ix,0])
        stable.append(y[ix].all(1))
        alternate.append((ix[0]!=b,y[ix[0],0],y[b,0],w['award'][b][0]))
        for j in ix:
            pairs.append((y[j,0],w['award'][j][0]))
    diff,won,other,source = np.array(alternate).T
    full,paired = np.array(pairs).T
    return dict(n=len(rows),hits=counts(hits),legal=counts(legal),stable=counts(stable),
                changes=int(diff.sum()),other=int(other.sum()),gained=int(sum(other&~won)),
                lost=int(sum(won&~other)),execution_gain=int(sum(other&~source)),
                execution_loss=int(sum(source&~other)),all_legal=int(sum(full)),preserved=int(sum(full&paired)))


def load(files):
    panels = []
    cpu = verified = branches = 0
    ids = set()
    for i,n in enumerate((55,30,29)):
        path = ROOT/f'panel-{i}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows = d['rows']
        assert len(rows)==n
        group = {r['launch'] for r in rows}
        assert not group & ids
        ids.update(group)
        panels.append(rows)
        cpu += d['cpu']
        branches += sum(r['branches'] for r in rows)
        verified += d['verified']
    return panels,cpu,verified,branches


def report():
    files = {Path(__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
    panels,cpu,verified,branches = load(files)
    scores = {k:[summary(g,i) for g in [*panels,sum(panels,[])]]
              for i,k in enumerate(('original','prepared'))}
    passed = [k for k,v in scores.items() if all(p['stable']['available'][-1]-p['stable']['rank'][0]>=4
                                                 for p in v[1:3])]
    return dict(scores=scores,passed=passed,cpu=cpu,verified=verified,branches=branches,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        for p in v[:3]:
            print(k,p['legal']['rank'],p['legal']['available'],p['stable']['available'],p['hits']['available'])
        print(v[3])
    print(d['passed'],d['cpu'],d['verified'],d['branches'])
