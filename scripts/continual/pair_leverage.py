"""CL1622. Offline bound on common pitch efforts at matched public cues."""
from itertools import product
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_lag_play as old
from .shared_lag_play import study, trial, train, run, law, fork, ref, src

ROOT = Path('artifacts/cl1622_pair_leverage')
CUES = ('revision','period','flight')
MENU = ((-1,0,0,0), *product(range(3),(0,2,4),(1,2,4),(-8,-4,0,4,8)))
PRACTICE = ('usual','exchange','uniform')
SCREEN = (*old.ARMS,'shoulder','distal')
TABLES = ('full','ratio','constant')


def cue_times(e):
    # First occurrence within the active part of the public packet stream.
    times = [None]*3
    for j,t in enumerate(e['frames']):
        a = t['effect']
        for i,seen in enumerate((a['n']==1 and a['request'] is not None and a['ratio'] is not None,
                                 t['choice']['period'] is not None, a['n']>=2)):
            if seen and times[i] is None:
                times[i] = j
    return times


def response(e, arm, shape):
    if arm in train.ARMS:
        return e['p'][train.ARMS.index(arm)]
    if arm=='uniform':
        return study.shifted(e['p'][0],1.)
    if arm in trial.ARMS:
        return trial.response(e['p'][0],shape,arm)
    assert arm in ('shoulder','distal')
    p = trial.response(e['p'][0],shape,'desk')
    shifted = study.shifted(p,1.25)
    take = slice(31,40) if arm=='shoulder' else slice(40,58)
    p[take] = shifted[take]
    return p


def pulse(x, t, action):
    """Replace one bounded rate request. Feedback and all limits remain active."""
    _, lag, duration, rate = MENU[action]
    if t is None or action==0:
        return
    part = x[t+lag:t+lag+duration]
    part[:,2:] = 0.
    # Cancel the built-in .32*v-.10*u before the ordinary quantizer.
    part[:,2::11] = rate
    part[:,4::11] = .10*24
    part[:,5::11] = -.32*8


def contexts(e, times):
    x = np.repeat(e['x'][None],len(MENU),axis=0)
    for i,(cue,*_) in enumerate(MENU):
        pulse(x[i],times[cue],i)
    return x


def cells(e, times, q):
    return [None if t is None else
            [float(e['frames'][t]['choice']['ratio']),float(q[e['r']['start']+t,3:6].mean())]
            for t in times]


def check_commands(e,u):
    start = e['r']['start']
    if start is None:
        assert np.all(u==e['tape'])
        return
    end = e['stop']
    assert abs(u).max()<=34 and abs(u[:,:,1:4]-e['origin']).max()<=34
    assert abs(np.diff(u,axis=1)).max()<=8
    acc = np.diff(u[:,start-2:end,1:4],n=2,axis=1)
    assert np.all(abs(acc)<=e['x'][:,:1])
    assert np.all(u[:,end:]==u[:,end-1:end])
    assert abs(u[:,end-1]-u[:,end-2]).max()<=4


def bound(play,sim,e,arm,p,prior,x,times,check):
    r = e['r']
    states = np.repeat(prior,len(x),axis=0)
    u,q = play(p,e,x,states,detail=True)
    prior[:] = states[:1]
    check_commands(e,u)
    y = sim(p,u,e['setup'])
    n = run.fit.prev.count(y,e['deadline'])
    if check is not None:
        np.testing.assert_array_equal(u[0,:,1:4],check[0])
        assert n[0]==check[1]
    changed = (u[:,:,1:4]!=u[0,:,1:4]).any(2)
    index = np.where(changed.any(1),changed.argmax(1),-1)
    for j,(cue,lag,_,_) in enumerate(MENU):
        if index[j]<0:
            assert n[j]==n[0]
        else:
            assert index[j]>=r['start']+times[cue]+lag
            # On the first changed write the measurement is still identical.
            assert np.array_equal(q[j,:index[j]+1],q[0,:index[j]+1])
    second = y[0,1,3]
    after = (index>=0)&(second>0)&((p[107]+index)/30>second)
    if after.any():
        assert np.all(y[after,1][:,[0,2,3,4]]==y[0,1,[0,2,3,4]])
    return dict(arm=arm,group=r['group'],seed=r['seed'],panel=e['panel'],offer=r['offer'],
                start=r['start'],stop=e['stop'],deadline=e['deadline'],offset=float(p[107]),
                times=times,cells=cells(e,times,q[0]),scores=n.tolist(),changed=index.tolist(),
                after=np.flatnonzero(after).tolist(),base=u[0,:,1:4].astype(int).tolist(),
                impacts=y[:,1:3,:4].tolist())


def cases(files,screen):
    shape = np.array(json.loads((trial.shape.ROOT/'results.json').read_bytes())['fits']['shape'])
    for history in train.histories(files,screen):
        for arm in (SCREEN if screen else PRACTICE):
            yield [(e,arm,response(e,arm,shape),cue_times(e)) for e in history]


def references(rows):
    i = old.MODES.index('base')
    return {(r['arm'],r['panel'],r['seed']):(r['tape'][i],r['scores'][i]) for r in rows}


def stage(play,sim,files,screen,checks):
    rows = []
    for batch in cases(files,screen):
        prior = run.start(1)
        for e,arm,p,times in batch:
            key = arm,e['panel'],e['r']['seed']
            check = checks[key] if screen and arm in old.ARMS else None
            rows.append(bound(play,sim,e,arm,p,prior,contexts(e,times),times,check))
        if len(rows)%48==0:
            print('screen' if screen else 'practice',len(rows),ref.job.cpu(),flush=True)
    assert len(rows)==(336 if screen else 168)
    return rows


def totals(n):
    return dict(hits=int(n.sum()),reached=[int((n>=k).sum()) for k in (1,2,3)])


def ceiling(rows):
    n = np.array([r['scores'] for r in rows])
    late = np.zeros_like(n,dtype=bool)
    for i,r in enumerate(rows):
        late[i,r['after']] = True
    result = dict(offers=len(rows),active=sum(r['start'] is not None for r in rows),
                  base=totals(n[:,0]))
    for cue,name in enumerate((*CUES,'all')):
        keep = np.array([c==cue or name=='all' or c<0 for c,*_ in MENU])
        best = n[:,keep].max(1)
        gains = [r for r,a,b in zip(rows,n[:,0],best,strict=True) if a<2<=b]
        result[name] = dict(**totals(best),pair_gains=len(gains),
            after=int(((n[:,0]<2)&((n>=2)&late&keep).any(1)).sum()),
            seeds=sorted({r['seed'] for r in gains}),groups=sorted({r['group'] for r in gains}))
    return result


def cell(key, observed, reverse=False):
    ratio, body = observed
    high = int(ratio>=.75)
    slow = int(body<.45)^int(reverse)
    return dict(constant=0,ratio=high,full=2*high+slow)[key]


def select(rows,key):
    n = np.array([r['scores'] for r in rows])
    options = []
    for cue in range(len(CUES)):
        groups = np.array([-1 if r['cells'][cue] is None else cell(key,r['cells'][cue]) for r in rows])
        actions = []
        for k in range(dict(constant=1,ratio=2,full=4)[key]):
            a = n[groups==k]
            candidates = []
            for j,(c,lag,length,rate) in enumerate(MENU):
                if j and c!=cue or (a[:,j]<a[:,0]).any():
                    continue
                candidates.append((int((a[:,j]>=2).sum()),int(a[:,j].sum()),
                                   -length,-abs(rate),-lag,-j))
            actions.append(-max(candidates)[-1])
        indices = np.array([0 if g<0 else actions[g] for g in groups])
        final = n[np.arange(len(rows)),indices]
        assert np.all(final>=n[:,0])
        options.append(dict(cue=cue,actions=actions,**totals(final)))
    return max(options,key=lambda t:(t['reached'][1],t['hits']))


def write(path,obj):
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(obj,allow_nan=False).encode(),mtime=0,compresslevel=4))


def main():
    archive = old.ROOT/'results.json.gz'
    saved = json.loads(gzip.decompress(archive.read_bytes()))
    files = [Path(k) for k in saved['pins']]
    assert src.pins(files)==saved['pins']
    files.extend([archive,Path(__file__),ROOT/'PROTOCOL.md'])
    with run.runtime() as play,law.runtime(fork) as sim:
        rows = stage(play,sim,files,False,{})
        stats = ceiling(rows)
        tables = {}
        if len(stats['all']['groups'])>=2:
            tables = {m:select(rows,m) for m in TABLES}
        eligible = any(t['reached'][1]>stats['base']['reached'][1] for t in tables.values())
        record = dict(rows=rows,stats=stats,menu=MENU,tables=tables,eligible=eligible,
                      pins=src.pins(files),cpu=ref.job.cpu())
        source = ROOT/'practice.json.gz'
        write(source,record)
        print('locked',stats,tables,flush=True)
        files.append(source)
        rows = stage(play,sim,files,True,references(saved['rows']))
        stats = {k:ceiling([r for r in rows if r['arm']==k or k=='all']) for k in (*SCREEN,'all')}
        write(ROOT/'bounds.json.gz',dict(rows=rows,stats=stats,pins=src.pins(files),cpu=ref.job.cpu()))
        print(stats['all'])


if __name__=='__main__':
    main()
