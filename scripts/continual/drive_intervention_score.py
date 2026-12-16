"""Verify and score the matched CL345 opening interventions."""
from pathlib import Path
import numpy as np
from . import drive_intervention as job
from .drive_intervention import ROOT,ROLES,digest,_read,_write


def summary(rows,j):
    def won(r,i):
        return bool(r['outcomes'][i]['side'])
    saved = [r['id'] for r in rows if won(r,j) and not won(r,0)]
    lost = [r['id'] for r in rows if not won(r,j) and won(r,0)]
    short = [r for r in rows if r['short']]
    shift = [np.subtract(r['outcomes'][j]['velocity'],r['outcomes'][0]['velocity'])
             for r in short if r['outcomes'][j]['velocity'] is not None]
    return dict(groups=[sum(won(r,j) for r in rows if r['group']==i) for i in range(2)],
           legal=sum(won(r,j) for r in rows),target=sum(r['outcomes'][j]['side']==r['sign'] for r in rows),
           contact=sum(r['outcomes'][j]['hit'] for r in rows),saved=saved,displaced=lost,
           short=len(short),short_saved=sum(won(r,j) for r in short),
           short_changed=sum(r['changes'][j] for r in short),exits=len(shift),
           forward_increase=sum(bool(v[1]>0) for v in shift),median_change=np.median(shift,axis=0).tolist())


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm,actor = body.Arm(),job.motor.Motor(False)
    files = {Path(job.__file__),Path(__file__)}
    cpu = 0.
    rows = []
    branches = 0
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        examples = list(job.examples(slot//2,files))[slot%2::2]
        for rec,(p,r,row,t) in zip(d['rows'],examples,strict=True):
            u = job.commands(actor,arm,p,r,row,t)
            values = job.validate(rec,p,r,row,t,u)
            rows.append(dict(id=rec['id'],group=slot//2,sign=r['sign'],outcomes=values,
                    short=row['own'],changes=[bool(np.any(x!=u[0])) for x in u]))
            branches += len(rec['events'])
    assert len(rows)==len({r['id'] for r in rows})==32
    scores = {role:summary(rows,j) for j,role in enumerate(ROLES)}
    m,b = scores['adaptive'],scores['original']
    gates = dict(net=m['legal']>=b['legal']+3,loss=len(m['displaced'])<=1,
              panels=all(x>=y for x,y in zip(m['groups'],b['groups'],strict=True)),
              controls=all(m['legal']>scores[k]['legal'] for k in ROLES[2:]))
    return dict(cpu=cpu,branches=branches,passed=all(gates.values()),tests=gates,scores=scores,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['branches'],d['tests'])
    for role,v in d['scores'].items():
        print(role,v)
