"""CL1064. Account for switches at identical arrivals and for changed replies."""
from pathlib import Path
from statistics import mean,median
import sys
from time import process_time
import numpy as np

from . import history_effect as run,motion_quality as motion
from .history_effect import ROLES,ROOT,states,worker,digest,live,source,PITCH


def verify(slot,files):
    path = ROOT/f'case-{slot}.json.gz'
    files.add(path)
    data = worker._read(path)
    assert all(digest(f)==v for f,v in data['pins'].items())
    files.update(map(Path,data['pins']))
    cpu = data['cpu']+worker._read(ROOT/f'cuts-{slot}.json')['cpu']
    limits = run.engine.motor.Motor(False).limits[:,:5]
    records = []
    for row,c in zip(data['rows'],states.cases(slot,files),strict=True):
        s,p,t,j,r,h = c
        assert row['key']==[r['game'],r['point'],t] and row['leg']==j
        tape = np.array(row['intent'])
        target,raw = tape.transpose(1,0,2)
        offer = p['placements']['delivered'][j]
        bounce = offer['near_bounce']
        start = np.asarray(h['ref'])
        n = min(20,min(row['steps']))
        assert n>=8
        scores = {}
        for a,k in enumerate(ROLES):
            u = np.array(row['u'][a][:n])
            q = np.array(row['q'][a][:n])
            np.testing.assert_array_equal(q[0],h['q'])
            if a==slot:
                np.testing.assert_allclose(q,[v[2] for v in p['obs'][t:t+n]],rtol=0.,atol=1.e-9)
                assert bool(row['side'][a])==offer['near_landed']
            ref,desired = start,target[0]
            errors = []
            for x,y in zip(u,raw[:n],strict=True):
                ref = np.clip(ref+x*limits[0],*limits[1:])
                desired = np.clip(desired+y*limits[0],*limits[1:])
                errors.append(np.rad2deg(abs(ref-desired)[PITCH]))
            metrics = motion.score(np.arange(n)/60,np.rad2deg(q),motion.AXES)['arm']
            scores[k] = dict(legal=bool(row['side'][a]),hit=row['hit'][a],
                             early=float(np.mean(errors[:8])),gap=float(np.mean(errors)),
                             turns=metrics['reversals'],jerk=metrics['jerk_per_speed'],
                             clip=int(np.sum(abs(u[:,PITCH])>=.8-1.e-9)))
        records.append(dict(game=r['game'],point=r['point'],leg=j,id=p['card']['id'],tick=r['tick'],
                            opening=not j and not p['opening_count'],scores=scores,n=n,
                            initial=float(np.linalg.norm(np.rad2deg(start-target[0]))),
                            residual=float(np.linalg.norm(np.rad2deg(np.subtract(h['q'],target[0])))),
                            arrival=None if bounce is None else dict(time=bounce['time'],xy=bounce['location'][:2],
                                                                    v=bounce['velocity'])))
    return records,cpu


def grade(rows,slot):
    baseline = ROLES[slot]
    parts = {}
    for part,group in [('all',rows),('opening',[r for r in rows if r['opening']]),
                        ('later',[r for r in rows if not r['opening']])]:
        def one(k):
            gain,loss = [],[]
            for r in group:
                a,b = r['scores'][k]['legal'],r['scores'][baseline]['legal']
                if a!=b:
                    (gain if a else loss).append([r['game'],r['point'],r['leg']])
            values = [r['scores'][k] for r in group]
            return dict(legal=sum(x['legal'] for x in values),hits=sum(x['hit'] for x in values),
                        gains=gain,losses=loss,jerk=median(x['jerk'] for x in values if x['jerk'] is not None),
                        turns=sum(x['turns'] for x in values),clip=sum(x['clip'] for x in values),
                        early=mean(x['early'] for x in values),gap=mean(x['gap'] for x in values))
        parts[part] = {k:one(k) for k in ROLES}
    assert len(rows)==parts['all'][baseline]['legal']+12
    return parts


def compare(a,b):
    out = []
    for i in range(12):
        x,y = ([r for r in v if r['game']==i] for v in (a,b))
        assert x[0]['id']==y[0]['id'] and x[0]['arrival']==y[0]['arrival']
        paired = []
        for r,s in zip(x[1:],y[1:]):
            if r['point']!=s['point'] or not (r['arrival'] and s['arrival']):
                break
            paired.append(dict(leg=r['leg'],shift=float(np.linalg.norm(np.subtract(r['arrival']['xy'],s['arrival']['xy']))),
                               ms=(s['arrival']['time']-r['arrival']['time'])*1000,
                               residual=[r['residual'],s['residual']]))
        out.append(dict(i=i,delta=len(y)-len(x),matched=paired))
    return out


def main():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(run.__file__),Path(motion.__file__),ROOT/'PROTOCOL.md'}
    groups,cpu = zip(*(verify(i,files) for i in range(4)))
    metrics = [grade(v,i) for i,v in enumerate(groups)]
    pairs = [compare(groups[i],groups[i+1]) for i in (0,2)]
    d = dict(groups=groups,metrics=metrics,pairs=pairs,cpu=sum(cpu)+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    worker._write(ROOT/'results.json',d)
    for m in metrics:
        print([(k,r['legal'],len(r['gains']),len(r['losses']),round(r['gap'],3)) for k,r in m['all'].items()])
    print(d['cpu'])


if __name__=='__main__':
    main()
