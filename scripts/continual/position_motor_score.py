"""CL1583. Measure action sensitivity as well as effect on moving contacts."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import position_motor as fit, stopping_play_score as old
from . import paired_lift as audit
from .position_motor import ROOT, src, prev, fork, law, ref, brake, OFFSETS

MODES = ('original','imitate','learned','fixed','exchange')


def original(e):
    a = np.broadcast_to(e['tape'],(3,*e['tape'].shape)).copy()
    if 'x' not in e:
        return a
    origin,stop,cut = e['origin'],e['stop'],e['cut']
    for index,shift in enumerate(OFFSETS):
        model = old.replay.pitch.Motor()
        model.revised = True
        u = a[index,cut-1,1:4]-origin
        v = u-(a[index,cut-2,1:4]-origin)
        for i,t in enumerate(e['observations'],cut):
            args = t['body'],u,v,e['ratio'],e['speed']
            d,_ = model.propose(t['h']+shift,e['ratio'],e['speed'],t['body'],np.zeros(3),u,v,.62)
            c = t['extended']
            if c:
                d = old.replay.follow(model,[c['h'],c['p']],*args)
            d = np.array(d)
            if e['screen']:
                y = u+brake.safe(d,u,origin)
            else:
                y = np.clip(np.clip(u+d,-34,34)+origin,-34,34)-origin
            a[index,i,1:4] = y+origin
            u,v = y,y-u
        a[index,stop:,1:4] = u+origin
    np.testing.assert_array_equal(a[0],e['tape'])
    return a


def candidates(e,record):
    w = np.array(record['learned'])
    yield original(e)
    yield from fit.issue(e,[record['imitate'],w])
    for mode in ('fixed','exchange'):
        x = None
        if 'x' in e:
            x = e['x'].copy()
            if mode=='fixed':
                initial = brake.active.state(brake.response.Profile())
                x[:,3] = np.clip((np.array(initial)-.45)/.32,-1.5,1.5)
            else:
                x[:,3] = x[[1,0,2],3]
        yield fit.issue(e,[w],x)[0]


def trial(sim,e,record):
    fit.check(sim,e)
    r,k,stop = e['r'],e['cut'],e['stop']
    acts = np.stack(list(candidates(e,record)))
    assert (acts[:,:,:k]==e['tape'][:k]).all() and (acts[:,:,:,::4]==e['tape'][:,::4]).all()
    assert abs(acts).max()<=34 and abs(acts[:,:,:,1:4]-e['origin']).max()<=34
    assert abs(np.diff(acts,axis=2)).max()<=8
    if k<stop:
        assert (acts[:,:,stop:,1:4]==acts[:,:,stop-1:stop,1:4]).all()
        acc = np.diff(acts[1:,:,k-2:stop,1:4],n=2,axis=2)
        assert np.all(abs(acc)<=np.where(e['h']<=0,4,7)[:,None])
    results = fit.evaluate(sim,e,acts)
    out = {}
    for name,tape,h in zip(MODES,acts,results,strict=True):
        n = prev.count(h,e['deadline'])
        active = r['start']
        motion = None if active is None else audit.motion(np.array(r['params']),tape[0],active,stop)
        gap = abs(tape[1:,:,1:4]-tape[:1,:,1:4])
        keep = (h[0,:,3]>0)&(h[0,:,3]<e['deadline'])
        out[name] = dict(hits=n.tolist(),motion=motion,maxgap=int(gap.max()),
                         issued=tape[0,k:stop,1:4].astype(int).tolist(),contacts=h[0,keep,:5].tolist(),
                         thresholds=[int(prev.count(h[:1],e['deadline'],t)[0]) for t in (35,40,45,50,55)])
    assert out['original']['hits'][0]==e['base']
    return dict(seed=r['seed'],offer=r['offer'],group=r['group'],panel=e['panel'],cut=k,
                start=r['start'],stop=stop,level=r['params'][109],table=out)


def stats(rows,name):
    ref = np.array([r['table']['original']['hits'][0] for r in rows])
    arms = [r['table'][name] for r in rows]
    hits = np.array([a['hits'] for a in arms])
    n = hits[:,0]
    gaps = np.array([a['maxgap'] for r,a in zip(rows,arms,strict=True) if r['cut']<r['stop']])
    motion = {}
    for side in ('issued','measured'):
        data = [a['motion'][side] for a in arms if a['motion']]
        motion[side] = dict(rapid=sum(x['rapid'] for x in data),turns=sum(x['reversals'] for x in data),
            jerk=float(np.median([x['jerk_per_speed'] for x in data])),
            speed=float(np.median([x['speed'] for x in data])))
    identify = lambda test:[[r['panel'],r['seed']] for r,b in zip(rows,test,strict=True) if b]
    return dict(hits=hits.sum(0).tolist(),floor=int(hits.min(1).sum()),
        reached=[int(sum(n>=i)) for i in (1,2,3,4,8)],median=float(np.median(n)),
        opens=[int(m) for r,m in zip(rows,n,strict=True) if r['offer']==0],
        active=len(gaps),missing=sum(r['start'] is None for r in rows),
        gained=identify(n>ref),lost=identify(n<ref),pairs_lost=identify((ref>=2)&(n<2)),
        gap=np.quantile(gaps,[.5,.9,1]).tolist(),motion=motion,
        fewer_than_three=sum(len(a['contacts'])<3 for a in arms),
        thresholds=np.sum([a['thresholds'] for a in arms],axis=0).tolist(),
        tail=max(a['motion']['hold_deg'] for a in arms if a['motion']))


def main():
    f = ROOT/'fit.json'
    record = json.loads(f.read_bytes())
    files = [Path(k) for k in record['pins']]
    assert src.pins(files)==record['pins']
    files += [f,Path(__file__),old.replay.pitch.WEIGHTS,brake.response.PRIOR]
    files += [Path(m.__file__) for m in (old,old.replay,old.replay.pitch,old.replay.pitch.stream,
              old.replay.pitch.stream.base,brake.response,brake.active,audit,audit.archive,audit.archive.motion)]
    with law.runtime(fork) as sim:
        rows = [trial(sim,e,record) for screen in (False,True) for e in fit.dataset(files,screen)]
    assert len(rows)==104
    summary = {}
    for panel in ('practice','constant','both'):
        part = [r for r in rows if (r['panel'].startswith('CL') if panel=='practice' else r['panel']==panel)]
        summary[panel] = {k:stats(part,k) for k in MODES}
        for k,s in summary[panel].items():
            print(panel,k,s['hits'],s['floor'],s['reached'],s['gap'],s['motion']['measured']['rapid'])
    result = dict(rows=rows,stats=summary,pins=src.pins(files),cpu=ref.job.cpu())
    with (ROOT/'results.json.gz').open('xb') as out:
        out.write(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
