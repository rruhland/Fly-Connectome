"""CL1326. Contrast weak and strong simulated collisions and public R8 logs."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median
import subprocess
from time import process_time
import numpy as np

from . import apparent_bounce as model, desk_motion as screen
from .desk_motion import logs,tangent,cover,run

ROOT = Path('artifacts/cl1326_apparent_bounce')


def measure(gaps,pair,t,q):
    z = (np.asarray(q)-q[0])@tangent.LEVER
    return model.observe(gaps,pair,lambda now:float(np.interp(now,t,z)))


def physical():
    data = json.loads(screen.DATA.read_text())
    history = logs.recorded()
    optical = subprocess.check_output(['git','show',cover.lens.DESK])
    assert sha256(history.encode()).hexdigest()==data['recordings'][logs.SOURCE]
    assert sha256(optical).hexdigest()==data['recordings'][cover.lens.DESK]
    real = cover.physical(optical)
    marks = list(csv.DictReader(StringIO(optical.decode())))
    for key,tape in logs.read(StringIO(history)):
        if int(key) not in real:
            continue
        gaps = [float(r['gap_r']) for r in marks if r['id']==key and r['gap_r'] and -100<=float(r['read_ms'])<=0]
        pair = cover.lens.landmarks(real[int(key)])
        t,_,q = map(np.asarray,zip(*tape))
        yield dict(id=int(key),view=measure(gaps,pair,t,q))


def simulated(r):
    held = []
    for d in r['detections']:
        if d['gate']['verified'] or len(held)>=5:
            break
        if d['face'] and d['ball']:
            held.append(d['ball'][2])
        else:
            held.clear()
    pair = cover.lens.sim_landmarks(r['detections'])
    if pair is None:
        return None
    begin = next(d['gate']['read'] for d in r['detections'] if d['gate']['verified'])
    gaps = [(d['face'][1]-d['ball'][1])/median(held) for d in r['detections']
            if d['ball'] and d['face'] and -.1000001<=d['gate']['read']-begin<=0]
    trace = [t for t in r['trace'] if t['obs']['now']>=begin-1.e-7]
    return measure(gaps,pair,[1000*(t['obs']['now']-begin) for t in trace],np.array([t['encoder'] for t in trace]))


def stats(rows):
    v = [r for r in rows if r['view']]
    out = dict(n=len(rows),known=len(v))
    if not v:
        return out
    for key in ('center','fixed','median'):
        e = [r['view'][key]-r['level'] for r in v]
        out[key] = dict(error=median(map(abs,e)),bias=median(e),
                        correct=sum((r['view'][key]>.65)==(r['level']>.65) for r in v))
    out['ambiguous'] = sum(r['view']['minimum']<=.65<r['view']['maximum'] for r in v)
    return out


def main():
    start = process_time()
    desk = list(physical())
    files = {Path(__file__),Path(model.__file__),ROOT/'PROTOCOL.md',screen.DATA,
             *map(Path,json.loads(screen.DATA.read_text())['pins'])}
    rows = []
    for m,k in [(run.prior.prior,'online'),(run.prior,'online'),(run,'nearest')]:
        for g in range(4):
            files.add(m.path(g))
            rows.extend(dict(study=m.ROOT.name,id=r['seed'],level=r['level'],view=simulated(r))
                        for r in run.play.sim.play.read(m.path(g)) if r['role']==k and r['offer']<8)
    assert len(rows)==96 and len(desk)==8
    report = {str(level):stats([r for r in rows if r['level']==level]) for level in sorted({r['level'] for r in rows})}
    report['all'] = stats(rows)
    for r in desk:
        print(r['id'],*[round(r['view'][k],3) for k in ('gap','center','fixed','minimum','maximum')])
    d = dict(report=report,rows=rows,desk=desk,cpu=process_time()-start,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(report,d['cpu'])


if __name__=='__main__':
    main()
