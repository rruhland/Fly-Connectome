"""CL1032. A stable memory with a broad alternative when timestamps disagree."""
import json
from math import exp,hypot,pi,sqrt
from pathlib import Path
from statistics import mean
from time import process_time

from . import fall_sync as fall,session_clock as stable,changing_clock as moving
from .camera_carry_score import load,score,sim

ROOT = Path('artifacts/cl1032_clock_mix')
NAMES = ('mixture','equal','raw','carry','initial')


def combine(carry,initial,dt):
    if dt is None:
        return dict.fromkeys(NAMES[:-1],carry)|dict(initial=initial)
    raw = max(20,min(80,initial+dt))
    delta = raw-carry
    sigma = hypot(4,7)
    odds = 3*60*exp(-.5*(delta/sigma)**2)/(sqrt(2*pi)*sigma)
    weight = (1+odds*(4/sigma)**2)/(1+odds)
    return dict(mixture=carry+weight*delta,equal=carry+.5*delta,raw=raw,carry=carry,initial=initial)


def delayed(r,extra):
    # Queue only existing observations. Make each wrist image eligible using
    # its shifted timestamp, preserving the original wrist processing time.
    latest = None
    pending,marks = [],[]
    for d in r['detections']:
        w = d['wrist']
        if w:
            pending.append(dict(w,stamp=w['stamp']+extra))
        while pending and pending[0]['stamp']+.001<=d['gate']['read']+1.e-10:
            latest = pending.pop(0)
        marks.append(dict(d,wrist=latest))
    return dict(r,detections=marks)


def panel(stream,meta):
    data = []
    for g in range(4):
        rows = [r for r in sim.play.read(stream.path(g)) if r['role'] in ('nearest','adapt')]
        learner = moving.Timing('adapt')
        learner.age = learner.start_age = anchor = rows[0]['delay_ms']
        for j,r in enumerate(rows):
            assert learner.age==r['delay_ms'] or stream is stable
            actual = meta['clocks'][g]['actual'] if stream is stable else meta['ages']['adapt'][13*g+j]['actual']
            changed = bool(stream is moving and meta['ages']['adapt'][13*g+j]['change'])
            values = {}
            for k,lag in [('original',0.),('slower',.012)]:
                obs = fall.difference(delayed(r,lag) if j and lag else r)
                dt = obs['deadline']
                values[k] = dict(dt=dt,**combine(learner.age,anchor,dt))
            data.append(dict(g=g,j=j,seed=r['seed'],actual=actual,change=changed,**values))
            learner.finish(r['trace'],not j)
    return data


def summary(data,mode):
    def error(rows):
        return dict(n=len(rows),seen=sum(r[mode]['dt'] is not None for r in rows),
                    **{k:mean(abs(r[mode][k]-r['actual']) for r in rows) for k in NAMES})
    a = [r for r in data if 0<r['j']<12]
    parts = dict(all=error(a),same=error([r for r in a if not r['change']]),
                 held=error([r for r in data if r['j']==12]))
    if any(r['change'] for r in a):
        parts.update(changed=error([r for r in a if r['change']]),
                     omit=[error([r for r in a if r['g']!=g]) for g in range(4)])
    return parts


def grade(moving,stable):
    m,s = moving,stable
    def checks(k):
        return dict(coverage=m['changed']['seen']>=8,
                    gain=all(v[k]<min(v['carry'],v['initial']) for v in (m['changed'],m['all'])),
                    omit=all(v[k]<v['carry'] for v in m['omit']),
                    stable=m['same'][k]<=m['same']['carry']+1,other=s['all'][k]<=s['all']['carry']+1)
    return {k:checks(k) for k in ('mixture','equal')}


def main():
    begin = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(fall.__file__)}
    old,move,prior = [load(m.ROOT/'results.json',files) for m in (fall,moving,stable)]
    for d in (old,move,prior):
        files.update(map(Path,d['pins']))
    data = dict(moving=panel(moving,move),stable=panel(stable,prior))
    for r,v in zip(data['moving'],old['data'],strict=True):
        assert r['seed']==v['seed'] and r['original']['raw']==v['deadline']['raw']
    result = {}
    for k in ('original','slower'):
        d = {f:summary(rows,k) for f,rows in data.items()}
        result[k] = dict(d,checks=grade(**d))
        print(k,result[k]['checks'])
        print(d['moving']['all'],d['moving']['changed'],d['moving']['same'],d['stable']['all'])
    result.update(data=data,cpu=process_time()-begin,pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
