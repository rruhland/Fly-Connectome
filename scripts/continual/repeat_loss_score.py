"""CL1370. What evidence is there for different successive responses?"""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import apparent_bounce_score as initial, arc_crossing_score as repeat
from .repeat_loss import ROOT,BRANCHES

PANELS = ('cl1368_surface_feedback/online','cl1335_lift_choice/fixed',
          'cl1336_changing_arm/initial','cl1296_sliding_switch')


def ratio(arc):
    if arc is None:
        return None
    face = arc['speed_mm_s']*.001
    closing = face-arc['approach']
    if closing<=0:
        return None
    return (arc['departure']-face)/closing


def compare(seed,first,later,level=None):
    return dict(seed=seed,level=level,first=first and first['center'],
                repeat={k:ratio(later and later.get(k)) for k in ('10','40','70','absolute')})


def summary(rows,d):
    pairs = [r for r in rows if r['first'] is not None and r['repeat'][d] is not None]
    if not pairs:
        return None
    a,b = np.array([[r['first'],r['repeat'][d]] for r in pairs]).T
    result = dict(n=len(a),first=float(np.median(a)),later=float(np.median(b)),
                  median=float(np.median(abs(a-b))),large=int((abs(a-b)>.10).sum()),
                  correlation=float(np.corrcoef(a,b)[0,1]))
    if pairs[0]['level'] is not None:
        y = np.array([r['level'] for r in pairs])
        result.update(errors=np.median(abs(np.stack([a,b])-y),axis=1).tolist(),
                      error_correlation=float(np.corrcoef(a-y,b-y)[0,1]))
    return result


def main():
    start = process_time()
    files = {Path(__file__),Path(initial.__file__),Path(repeat.__file__),BRANCHES}
    def load(path):
        files.add(path)
        data = json.loads(path.read_text())
        files.update(map(Path,data['pins']))
        return data
    load(BRANCHES)
    desk = load(initial.ROOT/'results.json')['desk']
    arcs = load(repeat.ROOT/'results.json')['desk']
    assert [r['id'] for r in desk]==[r['index']+50 for r in arcs]==list(range(51,59))
    groups = dict(desk=[compare(a['id'],a['view'],b['measurements']) for a,b in zip(desk,arcs,strict=True)])
    for label in PANELS:
        records = groups[label] = []
        for g in range(4):
            path = ROOT.parent/label/f'part-{g}.json.gz'
            files.add(path)
            with gzip.open(path) as f:
                for r in json.load(f):
                    if r['role']=='online' and r['offer']<8:
                        first = initial.simulated(r)
                        later = repeat.arc.native(repeat.prior.simulated(r))
                        records.append(compare(r['seed'],first,later,r['level']))
        assert len(records)==32
    combined = sum((groups[k] for k in PANELS),[])
    stats = {k:{d:summary(rows,d) for d in ('10','40','70','absolute')}
             for k,rows in dict(groups,all=combined).items()}
    for k,values in stats.items():
        print(k,values['40'])
    d = dict(groups=groups,stats=stats,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
