"""CL266. Compare reference and altered silhouettes, keeping gaps distinct."""
from pathlib import Path
import numpy as np
from . import color_replay as job
from .color_replay import ROOT,IDS,digest,_read,_write

NAMES = ('orange_on_white','auto_white','auto_orange')
GAPS = ('leading','interior','trailing')


def matches(a,b):
    return (a is not None and b is not None and np.linalg.norm(np.subtract(a[:2],b[:2]))<=2.
            and abs(a[2]-b[2])<=.1*a[2])


def metrics(rows,col):
    observed = [i for i,v in enumerate(rows) if v[0] is not None]
    hits = [i for i,v in enumerate(rows) if matches(v[0],v[col])]
    seen = [i for i,v in enumerate(rows) if v[col] is not None]
    first,last = observed[0],observed[-1]
    gaps = dict.fromkeys(GAPS,0)
    extra = gaps.copy()
    for i,v in enumerate(rows):
        if v[0] is None:
            name = 'leading' if i<first else 'trailing' if i>last else 'interior'
            gaps[name] += 1
            extra[name] += int(v[col] is not None)
    return dict(ticks=len(rows),reference=len(observed),matches=len(hits),seen=len(seen),
                identical=sum(rows[i][col]==rows[i][0] for i in observed),
                first=first,detected=seen[0] if seen else None,delay=hits[0]-first if hits else None,
                gaps=gaps,extra=extra)


def pool(paths):
    out = {k:sum(r[k] for r in paths) for k in ('ticks','reference','matches','identical','seen','seconds')}
    for name in ('extra','gaps'):
        out[name] = {k:sum(r[name][k] for r in paths) for k in GAPS}
    out['passes'] = (out['matches']>=.95*out['reference'] and sum(out['extra'].values())<=1
                     and all(p['delay'] is not None and p['delay']<=2 for p in paths))
    return out


def report():
    paths = []
    pins = {Path(__file__)}
    cpu = 0.
    for idx in IDS:
        path = ROOT/f'path-{idx}.json'
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        pins.add(path)
        cpu += data['cpu']
        for role,r in zip(('six','zero'),data['rows'],strict=True):
            assert (idx,role)==(r['index'],r['role'])
            paths.append(dict(index=idx,role=role,
                         scores={name:dict(**metrics(r['frames'],j+1),seconds=r['seconds'][j])
                                 for j,name in enumerate(NAMES)}))
    panels = {}
    for role in ('six','zero'):
        panels[role] = [{k:pool([p['scores'][k] for p in paths if p['role']==role and p['index']//8==group])
                         for k in NAMES} for group in (0,1)]
    advance = all(s[k]['passes'] for s in panels['six'] for k in NAMES[1:])
    return dict(panels=panels,advance=advance,paths=paths,cpu=cpu,
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in pins})


if __name__=='__main__':
    data = report()
    _write(ROOT/'results.json',data)
    print(data['advance'],data['cpu'])
    for role,panels in data['panels'].items():
        for i,panel in enumerate(panels):
            for k,p in panel.items():
                print(role,i,k,p['matches'],p['reference'],p['identical'],p['extra'],p['gaps'],round(p['seconds'],3))
