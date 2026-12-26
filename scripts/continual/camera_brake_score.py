"""CL1613. Verify the live decision and hold, independent of write logs."""
import gzip
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np

from . import camera_brake as go, position_play_score as ref, drive_loop as batch
from .position_play_score import old, timing, grade, audit
from .camera_brake import job, active, ROOT, PANELS, fit

STEP = fit.ref.STEP


def verify(g,panel,rows,packets):
    pending = []
    for r in rows:
        for t,age in zip(r['trace'],batch.ages(r),strict=True):
            if t['choice']:
                evidence = t['visionBound']
                assert abs(evidence['age']-age)<1.e-8
                pending.append((age,evidence))
            else:
                assert not t.get('visionBound')
    stream = iter(pending)
    safe = old.law.safe
    def protect(d,u,o):
        age,evidence = next(stream)
        v = safe(d,u,o)
        np.testing.assert_array_equal((u+v)*STEP,evidence['raw'])
        if age>.120-1/30:
            v = np.clip(v,-4,4)
        np.testing.assert_array_equal((u+v)*STEP,evidence['adjusted'])
        return v
    with active.config(panel) as clock:
        for r,frames in zip(rows,packets,strict=True):
            timing.verify(r,frames,clock)
        with patch.object(old,'OFFERS',job.OFFERS),patch.object(old.law,'safe',protect):
            proof = old.verify(rows,g,clock,'instant')
    assert next(stream,None) is None
    return proof


def settle(rows,mechanics):
    result = []
    history = []
    for r in rows:
        tr = r['trace']
        history.extend(t for seq in (r['warm'],r['idle'],r['prefix']['prep']) for t in seq)
        start = len(history)
        history.extend(tr)
        ix = next((j for j,t in enumerate(tr) if t['stopped']),None)
        if ix is None:
            assert not any(t['choice'] for t in tr) or tr[-1]['choice']  # right censored
            result.append(None)
            continue
        u = np.array([t['issued'] for t in tr])/STEP
        assert np.all(u[ix:]==u[ix-1])
        tape = history[:start+ix]
        args = dict(pause=True,sign=r['sign'],mechanics=mechanics,
                    commands=[x['issued'] for x in tape]+[tr[ix-1]['issued']]*16)
        actual = tr[ix:ix+16]
        if len(actual)<16:
            seq = json.loads(subprocess.check_output(['node','-e',audit.REPLAY],
                        input=json.dumps(args,allow_nan=False),text=True))[-16:]
            for t,point in zip(actual,seq):
                assert point[1]==t['measured']
            q = np.array([x[1] for x in seq])
        else:
            # audit.receipts independently reissued all original observations.
            q = np.array([x['measured'] for x in actual])
        change = u[ix-1]-u[ix-2]
        result.append(dict(stop=ix,extended=16-len(actual),peak=int(abs(change).max()),
                pitch=int(abs(change[1:4]).max()),travel=float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),
                excursion=float(np.linalg.norm(q-np.clip(q,np.minimum(q[0],q[-1]),np.maximum(q[0],q[-1])),
                    axis=1).max())))
    return result


def group(g,panel,files):
    rows,packets,_ = ref.source(g,panel,'base',files)
    target = go.path(g,panel)
    cost = ROOT/f'cost-{panel}-{g}.json'
    files.extend((target,cost))
    d = json.loads(cost.read_bytes())
    assert fit.src.pins([Path(x) for x in d['pins']])==d['pins']
    tested = json.loads(gzip.decompress(target.read_bytes()))
    proof = {'base':ref.verify(g,panel,'base',rows,packets),
             'cap':verify(g,panel,tested,d['receipts'])}
    with active.config(panel) as clock, job.condition(g,clock,'instant',[]) as src:
        mech = src.play.job.run.alternate(g)
    ends = [settle(x,mech) for x in (rows,tested)]
    out = []
    same = True
    for a,b,left,right in zip(rows,tested,*ends,strict=True):
        assert all(a[k]==b[k] for k in ('seed','level','offer','release_z','angle'))
        if same:
            assert all(a[k]==b[k] for k in ('warm','idle','prefix','local_body','x'))
        where = None
        limited = []
        for i,(t,v) in enumerate(zip(a['trace'],b['trace'],strict=True)):
            f = v.get('visionBound')
            clamped = f and f['raw']!=f['adjusted']
            if clamped:
                limited.append(i)
            if same:
                for k in ('encoder','measured','obs','started','stopped'):
                    assert t[k]==v[k]
                if t['issued']!=v['issued']:
                    assert clamped
                    same = False
            if t['issued']!=v['issued'] and where is None:
                where = i
        assert right is None or right['pitch']<=4
        common = audit.interval(a)&audit.interval(b)
        out.append(dict(group=g,seed=a['seed'],offer=a['offer'],level=a['level'],
                     earliest=where,clamps=limited,base=dict(grade.summarize(a,common),end=left),
                     cap=dict(grade.summarize(b,common),end=right)))
    return dict(rows=out,proof=proof,cpu=d['cpu'])


def summarize(result,mode):
    values = [r[mode] for r in result if r['level'] is not None]
    ends = [a['end'] for a in values if a['end']]
    v = np.array([x['hits'] for x in values])
    moving = [a['motion'] for a in values if a['motion']]
    return dict(hits=int(v.sum()),reached=[int(sum(v>=n)) for n in (1,2,3,4,8)],median=float(np.median(v)),
                first=[r[mode]['hits'] for r in result if not r['offer']],
                held=sum(r[mode]['active'] for r in result if r['level'] is None),
                active=sum(x['active'] for x in values),
                observed_stops=len(ends),jumps=sum(t['peak']>4 for t in ends),pitch=sum(t['pitch']>4 for t in ends),
                extended=sum(t['extended']>0 for t in ends),
                travel=np.quantile([t['travel'] for t in ends],[.5,.9,1]).tolist(),
                excursion=np.quantile([t['excursion'] for t in ends],[.5,.9,1]).tolist(),
                motion={k:dict(fast=sum(z[k]['fast'] for z in moving),
                   speed=float(np.median([z[k]['speed'] for z in moving])),
                   jerk=float(np.median([z[k]['jerk_per_speed'] for z in moving]))) for k in ('issued','measured')})


def main():
    files = grade.sources()+[Path(__file__),Path(ref.__file__),Path(batch.__file__),Path(go.__file__),go.JS]
    data = {}
    for panel in PANELS:
        batches = [group(g,panel,files) for g in range(4)]
        rows = [r for b in batches for r in b['rows']]
        stats = {k:summarize(rows,k) for k in ('base','cap')}
        data[panel] = dict(stats=stats,batches=batches)
        print(panel,stats,flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=data,cpu=job.base.cpu(),pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
