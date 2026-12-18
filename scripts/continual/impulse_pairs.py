"""CL549. Measured change in ball response after a change in motor behavior."""
from collections import defaultdict
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import impact_readout as sensor, feedback_forks as trial
from .feedback_forks import flow, worker, engine, digest

ROOT = Path('artifacts/cl549_impulse_pairs')
TEST = (trial.cuts.live.ROOT/'online/live-0.json.gz',)+tuple(
    flow.ROOT/k/f'live-{i}.json.gz' for i,k in enumerate(flow.ROLES))


def features(v,n,u):
    relative = v-u
    parallel = n*(relative@n)
    return np.column_stack((-parallel,relative-parallel))


def collect(arm,paths,files):
    obs_model = engine.motor.Motor(False).observer
    with np.load(sensor.gap.DATA) as z:
        shift = z['shift']
    seen = set()
    prefixes = {}
    for i,path in enumerate(paths):
        data = worker._read(path)
        files.add(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        for g in data['games']:
            assert g['complete'] and len(g['requests'])==g['returns']+1
            launch = g['points'][0]['card']['id']
            obs = [o for p in g['points'] for o in p['obs']]
            actions = [a for p in g['points'] for a in p['actions']]
            for j,r in enumerate(g['requests']):
                a = r['tick']
                if j==0:
                    prefix = obs[:a+1]
                    assert prefixes.setdefault(launch,prefix)==prefix
                seq = obs[a:a+60]
                sig = (launch,j,str(seq))
                if sig in seen:
                    continue
                seen.add(sig)
                ticks = [dict(x=o[1],q=o[2]) for o in seq]
                s = sensor.encounter(arm,shift,ticks)
                if s is None:
                    continue
                out = [(k,h['x']) for k,h in enumerate(ticks) if k>s['time']
                       and h['x'] is not None and h['x'][4]>.85]
                w = sensor.labels(s['time'],0,out)[0][1]
                x = obs_model.predict(*engine.motor.cam.features(obs[a][1]))
                n = s['n']
                tangent = s['offset']-n*(n@s['offset'])
                stop = min(len(seq),r.get('recovery',len(obs))-a,flow.H)
                yield dict(id=launch,leg=j,source=i,won=j<g['returns'],w=w,
                    X=features(s['incoming'],n,s['velocity']),radius=np.linalg.norm(tangent),
                    f=x,rates=np.asarray(actions[a:a+stop])[:,:5],obs=seq,**s)


def pairs(records):
    groups = defaultdict(list)
    for r in records:
        if not r['leg'] and np.isfinite(r['w']).all():
            groups[r['id']].append(r)
    return [(g[0],b,1/(len(g)-1)) for g in groups.values() for b in g[1:]]


def fit(rows,matched):
    def yy(a):
        return a['w']-a['velocity']
    if matched:
        data = [(np.sqrt(p)*(b['X']-a['X']),np.sqrt(p)*(yy(b)-yy(a)))
                for a,b,p in pairs(rows)]
    else:
        data = [(a['X'],yy(a)) for a in rows if np.isfinite(a['w']).all()]
    x,y = map(np.concatenate,zip(*data))
    return np.linalg.lstsq(x,y,rcond=None)[0]


def stats(records):
    return [dict(won=won,count=len(g),visible=sum(int(np.isfinite(r['w']).all()) for r in g),
                 gap_mm=np.percentile([1000*r['radius'] for r in g],[25,50,75]).tolist())
            for won in (False,True) for g in [[r for r in records if r['won']==won]]]


def run():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body
    t0 = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',sensor.gap.DATA,body.MODEL}
    files.update(Path(m.__file__) for m in (sensor,sensor.gap,sensor.gap.optical,
        sensor.gap.optical.pass_check,trial,flow,flow.archive,flow.prior,body,engine.motor,engine.motor.cam))
    arm = body.Arm()
    train = list(collect(arm,flow.SOURCES,files))
    test = list(collect(arm,TEST,files))
    assert {a['id'] for a in train}.isdisjoint(a['id'] for a in test)
    coefs = [[1.,1.],fit(train,False).tolist(),fit(train,True).tolist()]
    def errors(a,b):
        change = b['w']-a['w']
        residual = change-(b['velocity']-a['velocity'])
        return [float(np.linalg.norm(change))]+[float(np.linalg.norm(residual-(b['X']-a['X'])@c))
                for c in coefs]
    rows = [dict(id=a['id'],src=[a['source'],b['source']],awards=[a['won'],b['won']],
                 weight=p,error=errors(a,b)) for a,b,p in pairs(test)]
    score = np.average([v['error'] for v in rows],axis=0,weights=[v['weight'] for v in rows])
    d = dict(train=stats(train),test=stats(test),train_pairs=len(pairs(train)),test_pairs=len(rows),
             launches=len(set(v['id'] for v in rows)),coefs=coefs,errors=score.tolist(),
             both_lost=sum(not any(v['awards']) for v in rows),
             changed=sum(sum(v['awards'])==1 for v in rows),cpu=process_time()-t0)
    print(d)
    worker._write(ROOT/'results.json',dict(d,rows=rows,pins={
        str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run()
