"""CL1309. Offline paired sensitivity to moving along the paddle at contact."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import sliding_switch as run, sliding_impact as fork,edge_track,blade_learning

ROOT = Path('artifacts/cl1309_surface_slide')
ROLES = ('base','smooth','inward','reverse')


def direction(w,h):
    # Effect of the first few direct increments on approach pitch and
    # rigid vertical / tangential velocity at h. Columns are in encoder counts.
    n = int(np.ceil(h))
    lag = h-np.arange(n)
    pitch = np.clip(lag[:,None]-np.arange(8),0,1)@w.T
    v = np.stack([np.interp(lag-.5,np.arange(-1,9),np.r_[0.,a,0.]) for a in w],axis=1)
    y,z = blade_learning.TANGENT
    protect = np.stack([pitch.ravel(),(v*z).ravel()])
    tangent = (v*y).ravel()
    p = tangent-protect.T@np.linalg.pinv(protect.T)@tangent
    return (p/max(1.e-9,np.max(np.abs(p)))).reshape(n,3)


def choose(trace,delay):
    track = edge_track.Track(delay*.001)
    for k,t in enumerate(trace):
        y = track.observe(t['obs']).get('track')
        if y is None or not t['opening'] or not t['readout'] or not t['started'] or t['stopped']:
            continue
        h = 30*(t['opening']['time']-.5-t['obs']['now'])
        if 2<=h<=5:
            return k,h,y,direction(np.array(t['readout']['weights']),h)


def branch(r,source):
    u = np.array(r['commands'][0])
    origin = np.rint(r['params'][110:115]).astype(int)
    start,stop = r['cut'],r['length']
    decision = choose(source['trace'],source['delay_ms'])
    if decision is None:
        return {},np.stack([u]*4)
    k,h,y,d = decision
    at = k-start
    assert at>=0 and at<stop
    demand = np.tile(np.diff(u,axis=0,prepend=origin[None]),(3,1,1)).astype(float)
    demand[:,at:at+len(d),1:4] += np.array([0.,-4.,4.])[:,None,None]*np.sign(y)*d
    perturbed = fork.search.smooth(u,origin,at,stop,demand)
    assert np.all(perturbed[:,:at]==u[:at]) and np.all(perturbed[:,stop:]==u[stop:])
    return dict(tick=k,lead=h,track=y),np.concatenate([u[None],perturbed])


def capture(g):
    with (patch.object(fork,'run',run),patch.object(run,'FRICTION',run.prior.FRICTION,create=True)):
        return fork.capture(g)


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,costs = zip(*pool.map(capture,range(4)))
    raw = {r['seed']:r for g in range(4) for r in run.play.sim.play.read(run.path(g))[:8]}
    source = fork.source().replace('hit[0]=lift; hit[1]=0; hit[2]=r;',
                                   'hit[0]=v[1]; hit[1]=0; hit[2]=surface[1];')
    assert source.count('hit[2]=surface[1]')==1
    rows = []
    with fork.runtime() as test,patch.object(fork,'source',lambda:source),fork.runtime() as side:
        audit = fork.verify(test,sum(packs,[]))
        for r in sum(packs,[]):
            record = raw[r['seed']]
            info = dict(seed=r['seed'],room=r['group'])
            rows.append(info)
            if 'params' not in r:
                continue
            cue,u = branch(r,record)
            first = test(r['params'],u)
            second = side(r['params'],u)
            np.testing.assert_array_equal(first[:,:,[1,3,4]],second[:,:,[1,3,4]])
            _,n,rough = fork.search.score(first,u,r['params'][110:115])
            info.update(cue)
            for i,k in enumerate(ROLES):
                hits = first[i,:,3]>0
                a = dict(powered=int(n[i]),contacts=int(sum(hits)),rough=float(rough[i]))
                if a['contacts']>=2:
                    a.update(lift=first[i,1,0],rim=first[i,1,2],handle=second[i,1,2],outgoing=second[i,1,0])
                if a['contacts']>=3:
                    a.update(third=first[i,2,2])
                info[k] = a
            if 'track' in info:
                if len(record['contacts'])>=2:
                    assert abs(info['base']['outgoing']-record['contacts'][1]['outgoing'][1])<1.e-7
                if all('outgoing' in info[k] for k in ROLES):
                    info['contrast'] = {f:np.sign(info['track'])*(info['reverse'][f]-info['inward'][f])*1000
                                        for f in ('handle','outgoing','lift')}
    eligible = [r for r in rows if 'contrast' in r]
    stats = dict(n=len(rows),acted=sum('track' in r for r in rows),matched=len(eligible))
    for f in ('handle','outgoing','lift'):
        a = [r['contrast'][f] for r in eligible]
        stats[f] = dict(median=float(np.median(a)),mean=float(np.mean(a)),positive=int(sum(x>0 for x in a)))
    for k in ROLES:
        stats[k] = dict(second=[r['seed'] for r in rows if k in r and r[k]['powered']>=1],
                        pairs=[r['seed'] for r in rows if k in r and r[k]['powered']>=2],
                        third=[r['seed'] for r in rows if k in r and r[k]['contacts']>=3])
    sources = [r.ROOT/'results.json' for r in (run,fork)]
    files = {Path(__file__),Path(blade_learning.__file__),Path(edge_track.__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(p) for src in sources for p in json.loads(src.read_text())['pins'])}
    data = dict(rows=rows,audit=audit,stats=stats,cpu=sum(costs)+process_time()-start,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    print(audit,stats,data['cpu'])
    (ROOT/'results.json').write_text(json.dumps(data,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
