"""CL309. Verify both controllers over the same 28 development launches."""
from pathlib import Path
import numpy as np
from .arrival_repeat import ROOT,audit,base,cap,drop,digest,_read,_write
from . import arrival_repeat as job


def diff(rows,previous,role):
    a = [t for r in rows for t in r['trials'] if t['role']==role]
    b = [t for r in previous for t in r['trials'] if t['role']=='student']
    assert len(a)==len(b)==56
    def masks(ts):
        return np.array([[t['side']==t['sign'],bool(t['side'])] for t in ts])
    x,y = masks(a),masks(b)
    return dict(save=(x&~y).sum(0).tolist(),loss=(~x&y).sum(0).tolist())


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {Path(__file__),Path(job.__file__)}
    arm,player = body.Arm(),base.motor.Motor(False)
    cpu = 0.
    rows,previous = [],[]
    for slot in range(4):
        path,old = ROOT/f'case-{slot}.json.gz',cap.ROOT/f'case-{slot}.json.gz'
        files.update([path,old])
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        offset = drop.learn(arm,slot)[0]['all']
        archive = _read(cap.repeat.ROOT/f'case-{slot}.json.gz')['rows'][slot::4]
        pilot = cap.job.ROOT/f'case-{slot}.json.gz'
        files.add(pilot)
        exclude = {r['launch'] for r in _read(pilot)['rows']}
        for r,w,v in zip(data['rows'],archive,_read(old)['rows'],strict=True):
            assert r['delay']==0 and r['launch']==v['launch'] and r['h']==v['h']==w['h']
            assert r['launch'] not in exclude
            audit.audit(arm,player,offset,r,w)
            rows.append(r)
            previous.append(v)
    assert len(rows)==len({r['launch'] for r in rows})==28
    stats = audit.summary(rows)
    panels = [audit.summary([r for r in rows if r['panel']==p]) for p in range(3)]
    passed = audit.gates(stats,stats,0)['keep']
    def timing(ns):
        return dict(n=len(ns),p99_us=float(np.percentile(ns,99)/1000),
                    max_us=float(max(ns)/1000),late=int(np.sum(np.array(ns)>1e9/60)))
    repeated = ('fixed','online')
    times = {k:timing([ns for r in rows for t in r['trials'] if t['role']==k for ns in t['ns']])
             for k in repeated}
    times['cue'] = timing([r['cue_ns'] for r in rows])
    return dict(stats=stats,panels=panels,passed=passed,cpu=cpu,latency=times,
         vs_student={k:diff(rows,previous,k) for k in repeated},
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['passed'],r['latency'],r['vs_student'])
    for k,v in r['stats'].items():
        print(k,*v.values(),[p[k]['target'] for p in r['panels']])
