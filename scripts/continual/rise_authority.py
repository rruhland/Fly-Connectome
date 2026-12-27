"""CL1691. Short rate interventions anchored at the actual delivered observations."""
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import early_material as optical, retained_effect_screen as old
from .retained_effect_screen import film, run, motor, ref, timing, law, fork, src

ROOT = Path('artifacts/cl1691_rise_authority')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '5df14957e6c956024a03f49498e5abb0d0822eadec40ac1510fddf357d5a32bb'
DATA = ROOT/'responses.json.gz'
STAGES = ('early','positive','energy','revision')
AXES = ('shoulder','elbow','wrist','all')
MENU = [('base',0,0),*product(AXES,(1,2),(-6,6,-20,20))]


def cuts(trace):
    times, _ = optical.observe(trace)
    if not times:
        return {}
    return dict(early=times['start']+2,**{key:times[key] for key in STAGES[1:]})


def features(trace, at):
    """Information before issuing the command on read at. No subsequent optical samples."""
    prefix = [t for t in trace if t['i']<=at]
    current = prefix[-1]
    assert current['i']==at
    m = current['rateReadout']
    valid = [p for t in prefix for p in t['obs']['samples'] if p]
    pt = valid[-1]
    age = current['obs']['now']+.5-pt['t']
    first = next(t for t in prefix if t['choice'])
    origin = np.array(next(t for t in prefix if not t['choice'])['issued'][1:4])/run.STEP
    u = np.array([t['issued'][1:4] for t in prefix[-3:-1]])/run.STEP
    v = u[1]-u[0]
    z = np.array(current['encoder'])/run.STEP
    assert z.shape==(3,)
    clock = [m['h']/1.5,m['speed']/.3,m['ratio']/.10,(at-first['i'])/2,
             pt['z']/.040,pt['vz']/.60,age/.040]
    posture = np.r_[origin/10.,u[1]/12.,v/4.,(u[1]-z)/10.,np.array(m['body'])/.15]
    return clock,posture.tolist()


def branches(base,times,start):
    n = 1+(len(MENU)-1)*len(times)
    x = np.repeat(base,n,axis=0)
    index = {}
    i = 0
    for stage,at in times.items():
        k = at-start
        assert 0<=k<len(base[0])
        index[stage] = [0]
        for axis,length,delta in MENU[1:]:
            i+=1
            index[stage].append(i)
            col = slice(2,None,11) if axis=='all' else 2+11*AXES.index(axis)
            x[i,k:k+length,col] += delta
    return x,index


def robust(h,n,end):
    """Boolean response labels for each action on all three timing variants together."""
    t = h[...,3]
    valid = (t>0)&(t<end)
    delta = h[...,1]-h[:,:1,1]
    success = valid & valid[:,:1] & (delta>=.003) & (n>0) & (n>=n[:,:1])
    return success.all(0)


def rapid(track):
    n = np.zeros(len(track),int)
    for j,deltas in enumerate(np.diff(track,axis=1)*30.):
        for axis in deltas.T:
            i = np.flatnonzero(abs(axis)>3.)
            turns = i[1:][np.diff(np.sign(axis[i]))!=0]
            n[j] += (np.diff(turns)<=3).sum()
    return n


def reissue(e,record,fit,incoming,play,sim):
    r = e['r']
    assert r['seed']==record['seed']
    start,stop = r['start'],e['stop']
    t = cuts(record['trace'])
    assert bool(t)==bool(e['frames'])
    x,lookup = branches(old.actions(e,fit),t,start+1 if start is not None else 0)
    memory = np.repeat(incoming,len(x),axis=0)
    p = e['p'][0]
    u,q = play(p,e,x,memory,detail=True)
    np.testing.assert_array_equal(u[0],e['tape'])
    motor.check_commands(e,u)
    rollouts = [sim(timing.desynchronize(p,tick),u,e['setup']) for tick in (0,-6,6)]
    for y in rollouts:
        if t:
            np.testing.assert_array_equal(y[1+len(MENU)-1:,0],np.repeat(y[:1,0],3*(len(MENU)-1),axis=0))
    actual = rollouts[0][0]
    np.testing.assert_allclose(actual[actual[:,3]>0,:5],np.array(r['expected']).reshape(-1,5),rtol=0,atol=1.e-7)
    row = dict(seed=r['seed'],group=r['group'],offer=r['offer'],panel=e['panel'],
               level=record['level'],deadline=e['deadline'],times=t,stages={})
    n,high = [np.stack([run.fit.prev.count(y,e['deadline'],rise) for y in rollouts]) for rise in (45,50)]
    if not t:
        assert not n.any()
        return row,memory[:1].copy()
    assert start+1==e['frames'][0]['i'] and p[107]==1
    for j,frame in enumerate(e['frames']):
        np.testing.assert_allclose(q[0,start+j,6:],frame['encoder'],atol=1.e-9,rtol=0)
    measured = rapid(q[:,start:min(stop+1,q.shape[1]),:3])
    issued = rapid(run.STEP*u[:,start-1:stop,1:4])
    for key,idx in lookup.items():
        cut = t[key]-1
        np.testing.assert_array_equal(u[idx,:cut],np.repeat(u[:1,:cut],len(idx),axis=0))
        np.testing.assert_array_equal(q[idx,:cut+1,:3],np.repeat(q[:1,:cut+1,:3],len(idx),axis=0))
        command = u[idx,cut,1:4]-u[0,cut,1:4]
        dy = np.stack([y[idx,1,:5] for y in rollouts])
        gains = robust(dy,n[:,idx],e['deadline'])
        clock,posture = features(record['trace'],t[key])
        delta = (u[idx]!=u[0]).any(-1)
        first = np.where(delta.any(1),delta.argmax(1)-cut,-1)
        row['stages'][key] = dict(clock=clock,posture=posture,rawDelta=command.tolist(),
                 first=first.tolist(),outcome=dy.tolist(),eligible=gains.tolist(),hits=n[:,idx].tolist(),
                 high=high[:,idx].tolist(),rapid=measured[idx].tolist(),issued=issued[idx].tolist())
    return row,memory[:1].copy()


def main():
    assert sha256(PLAN.read_bytes()).hexdigest()==LOCK
    paths = [PLAN,Path(__file__),*run.sources(),Path(optical.__file__),Path(old.__file__),
             Path(timing.__file__),Path(old.prior.__file__),Path(motor.__file__),
             Path(motor.check_commands.__code__.co_filename)]
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for name,source in film.PANELS.items():
            fitfile = source.ROOT/'fit.json'
            paths.append(fitfile)
            fit = json.loads(fitfile.read_bytes())
            for g,history in enumerate(film.histories(paths,name)):
                records = optical.read(source.ROOT/f'tree-{g}.json.gz')
                assert len(records)==7 and not any(t['started'] for t in records[-1]['trace'])
                m = run.start(1)
                for e,r in zip(history,records[:-1],strict=True):
                    row,m = reissue(e,r,fit,m,play,sim)
                    rows.append(row)
            print(name,ref.job.cpu(),flush=True)
    assert len(rows)==48
    record = dict(rows=rows,cpu=ref.job.cpu(),menu=MENU,pins=src.pins(paths))
    with DATA.open('xb') as f:
        f.write(gzip.compress(json.dumps(record,separators=(',',':'),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
