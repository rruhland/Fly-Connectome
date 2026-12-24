"""CL798. Score image-aligned diagnostics separately from simulated impacts."""
from hashlib import sha256
import json
from statistics import median
from time import process_time
from unittest.mock import patch
from . import unseen_mount as study, early_revision_score as old, desk_landmarks

base,sim,audit=study.base,study.sim,old.audit


def metrics(r):
    s=audit.base.metrics(r)
    return dict(s,level=r['level'],sign=r['sign'],angle=r['angle'],
                marks=desk_landmarks.sim_landmarks(r['detections']),
                forward=[1000*h['outgoing'][1] for h in r['contacts'][:3]])


def load():
    groups={k:[] for k in study.ANGLES}
    waits={k:[] for k in groups}
    hashes={}
    with patch.object(sim.motor.long_offer,'LAST',59),sim.play.engine(base.SCRIPT) as engine:
        for group in range(4):
            for k in groups:
                path=study.path(k,group)
                hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                rows=sim.play.read(path)
                for r,(key,level,j) in zip(rows,study.cases(group),strict=True):
                    assert all(r[a]==v for a,v in key.items()) and r['role']=='plain'
                    assert (r['angle'],r['level'],r['offer'])==(k,level,j)
                    with study.mount(k,level):
                        audit.verify(r,base.exchange(engine,None))
                    if level is None:
                        waits[k].append(dict(seed=r['seed'],allowed=any(t['started'] for t in r['trace']),
                                         wrote=any(any(t['issued']) for t in r['trace'])))
                    else:
                        groups[k].append(metrics(r))
    return groups,waits,hashes


def summary(g):
    marks=[r['marks'] for r in g if r['marks']]
    stats={k:old.med([v[k] for v in marks]) for k in ('interval_ms','drift_r','rise_r')}
    def at(j):
        m=[r for r in g if len(r['contacts'])>j]
        return dict(n=len(m),forward=old.med([r['forward'][j] for r in m]),
                    radius=old.med([r['contacts'][j][2] for r in m]),
                    time=old.med([1000*r['contacts'][j][3] for r in m]))
    return dict(audit.previous.summarize(g),**stats,available=len(marks),
                tip=sum(m['drift_r']>=1.5 for m in marks),hits=[at(j) for j in range(3)])


def grade(groups):
    scores={k:summary(g) for k,g in groups.items()}
    orig,a,b=(scores[k] for k in study.ANGLES)
    passed=(all(v['available'] for v in scores.values()) and 2*a['tip']>=a['available']
            and a['drift_r']-orig['drift_r']>=1 and orig['drift_r']-b['drift_r']>=1
            and orig['pair']-min(a['pair'],b['pair'])>=4)
    return dict(scores=scores,passed=passed)


if __name__=='__main__':
    start=process_time()
    groups,waits,hashes=load()
    d=dict(grade(groups),groups=groups,waits=waits,hashes=hashes)
    (study.ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    for k,s in d['scores'].items():
        print(k,s['available'],s['tip'],s['drift_r'],s['pair'],s['triple'],s['all_active'],s['hits'])
    print('Advance',d['passed'],'CPU',process_time()-start)
