"""CL1163. Audit whether simulated second flights allow the same visual response time."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from . import camera_margin as lens,desk_landmarks as eye,drop_switch as run

ROOT = Path('artifacts/cl1163_margin_gap')


def inspect(r):
    marks = eye.sim_marks(r['detections'])
    drop = lens.optical.spot.Drop(lens.optical.spot.History())
    obs = []
    for m in marks:
        drop.observe(m.read,m.frame,m.gap,m.dx)
        if 'first_ms' in drop.result and len(obs)<3 and None not in (m.gap,m.dx):
            obs.append(m.read)
    origin = next((d['gate']['read'] for d in r['detections'] if d['gate']['verified']),None)
    seen = drop.result
    deadlines,intervals = {},{}
    if 'second_ms' in seen:
        deadlines['optical'] = seen['second_ms']-40
        intervals['optical'] = seen['second_ms']-seen['first_ms']
    if len(r['contacts'])>1:
        a,b = (t['time'] for t in r['contacts'][:2])
        intervals['contact'] = 1000*(b-a)
        if origin is not None:
            deadlines['contact'] = 1000*(b-origin)
    return dict(seed=r['seed'],start=origin,reads=obs,intervals=intervals,
                margins={k:[t-x-100 for x in obs] for k,t in deadlines.items()})


def grade(rows,name):
    spans = [r['intervals'][name] for r in rows if name in r['intervals']]
    values = [r['margins'][name] for r in rows if name in r['margins']]
    def stats(j):
        v = [a[j] for a in values if len(a)>j]
        return dict(n=len(v),median=median(v) if v else None,positive=sum(x>0 for x in v))
    return dict(interval=median(spans) if spans else None,count=len(spans),
                marks=[stats(j) for j in range(3)])


def main():
    start = process_time()
    archive = run.ROOT/'results.json'
    real = ROOT.parent/'cl1162_camera_margin/results.json'
    d = json.loads(real.read_text())['40']
    reference = d['grades'][2]['positive']/len(d['rows'])
    files = {Path(__file__),ROOT/'PROTOCOL.md',archive,real,Path(eye.__file__),
             *map(Path,json.loads(archive.read_text())['pins']),*map(Path,json.loads(real.read_text())['pins'])}
    rows = {k:[] for k in run.ROLES}
    for g in range(4):
        for r in run.play.sim.play.read(run.path(g)):
            if r['level'] is not None:
                rows[r['role']].append(inspect(r))
    scores = {}
    for k,v in rows.items():
        assert len(v)==32
        scores[k] = {name:grade(v,name) for name in ('optical','contact')}
        print(k,[(name,s['count'],round(s['interval']),[(m['n'],m['positive'],round(m['median']))
                            for m in s['marks']]) for name,s in scores[k].items()])
    mismatch = {name:all(s[name]['marks'][2]['positive']/32>=reference+.25 for s in scores.values())
                for name in ('optical','contact')}
    result = dict(rows=rows,scores=scores,mismatch=mismatch,reference=reference,cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
