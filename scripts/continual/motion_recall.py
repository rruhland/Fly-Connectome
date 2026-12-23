"""CL740. Score one-read errors prequentially. Keep timing truth in diagnosis only."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np
from . import joint_moments as old, crossing_room as room

ROOT=Path('artifacts/cl740_motion_recall')
TICK=room.TICK
METHODS=('reset','frozen','pool','recall','scrambled')


def public(row):
    def sample(t):
        q=np.floor(np.array(t['measured'][1:4])/TICK+.5)*TICK
        return dict(q=q.tolist(),u=t['issued'][1:4])
    return [sample(t) for t in row['trace']]


def replay(rows):
    raw=subprocess.check_output(['node','scripts/continual/motion_recall.cjs'],
                                input=json.dumps([public(row) for row in rows]),text=True)
    return json.loads(raw)


def measure(trace):
    x=[t for t in trace if t['pending']]
    err=np.asarray([np.subtract(t['predicted'],t['current']) for t in x]).reshape(-1,3)
    joint=np.mean(abs(err),axis=1)
    speed=abs(err@room.LEVER)*30000
    def mae(v):
        return float(v.mean()) if len(v) else None
    return dict(active=len(x),full=[mae(joint),mae(speed)],early=[mae(joint[:6]),mae(speed[:6])],
                curve=joint[:6].tolist(),posterior=[r['mass'] for r in x[:6]])


def speed(w,ages,du):
    # Same centered derivative as CL739, conditional on the recorded inputs.
    cols=np.arange(8)+.5
    kernel=np.maximum(0.,1-abs(ages[:,None]-cols))
    return float(((kernel@w.T)*du).sum(axis=0)@room.LEVER*30000)


def diagnose(row,models,baseline):
    trace=row['trace']
    if not any(t['readout'] for t in trace):
        return None
    hit=row['contacts'][1]
    t=hit['time']*30+15
    j=int(np.floor(t-2))
    ask=trace[j]['readout']
    assert ask
    at=j+ask['h']
    u=np.array([r['issued'][1:4] for r in trace])
    du=np.diff(u,axis=0,prepend=0.)
    assert np.allclose(ask['weights'],models['reset'][j]['weights'],atol=1.e-10)
    # Do not condition on any command after impact even at a late forecast.
    k=int(np.ceil(t))
    age=t-np.arange(k)
    w={name:np.array(m[j]['weights']) for name,m in models.items()}
    v={name:speed(a,age,du[:k]) for name,a in w.items()}
    forecast=speed(w['reset'],at-np.arange(k),du[:k])
    rig=old.old.rig_for(row['mode'],row['flex'])[0]
    world=room.Account(rig,row['seed'],'drop')
    if row['swap']:
        world.flex.omega*=1.27
    _,influence=room.kernels(age,world,row['swap'])
    model=float((du[:k]*influence).sum()*1000)
    world.rig=old.old.rig_for(row['mode'],False)[0]
    rigid=float((du[:k]*room.kernels(age,world,row['swap'])[1]).sum()*1000)
    # Last onset of a net upward command after preparation, ignoring pauses.
    change=np.sign(du[:k].sum(axis=1))
    previous=0
    reversal=None
    for i,x in enumerate(change):
        if x and previous>0 and x<0:
            reversal=(t-i)*1000/30
        if x:
            previous=x
    room_left=(u[j-1]+room.LIMIT)/TICK
    return dict(lost=bool(room.score.active(baseline['contacts'][1]) and not room.score.active(hit)),
                at=j,remaining_counts=room_left.tolist(),last_up_ms=reversal,
                error_ms=(at-t)*1000/30,requested=ask['speed']*1000,
                original_time=forecast,actual_time=v,rigid=rigid,model=model,actual=hit['speed']*1000)


def summary(records):
    later=[r for r in records if r['seed']>73901 and r['diagnosis']]
    def mean(g,k,key,dim):
        return float(np.mean([r['scores'][k][key][dim] for r in g]))
    def panel(g):
        return {k:{key:[mean(g,k,key,i) for i in (0,1)] for key in ('early','full')}
                for k in METHODS}
    groups=dict(later=panel(later),all=panel([r for r in records if r['diagnosis']]),
                switch=panel([r for r in later if r['seed'] in (73903,73905,73907)]),
                same=panel([r for r in later if r['seed'] not in (73903,73905,73907)]))
    checks={}
    for k in ('reset','frozen','pool','scrambled'):
        a,b=[groups['later'][name]['early'] for name in ('recall',k)]
        by_seed=[sum(r['scores'][k]['early'][0]-r['scores']['recall']['early'][0]
                     for r in later if r['seed']==s) for s in range(73902,73909)]
        checks[k]=dict(fraction=1-a[0]/b[0],trim=sum(by_seed)-max(by_seed),by_seed=by_seed,
                       passed=a[0]<=.9*b[0] and a[1]<b[1] and sum(by_seed)>max(by_seed))
    return dict(passed=all(checks[k]['passed'] for k in checks if k!='pool'),checks=checks,panels=groups)


def main():
    start=process_time()
    hashes=json.loads((old.ROOT/'results.json').read_text())['hashes']
    rows={}
    for p,h in hashes.items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h
        for row in old.play.read(Path(p)):
            rows[row['seed'],row['flex'],row['role']]=row
    records=[]
    for flex in (False,True):
        seq=[rows[s,flex,'online'] for s in range(73901,73909)]
        out=replay(seq)
        for i,row in enumerate(seq):
            seed=row['seed']
            models={k:out[k][i]['trace'] for k in METHODS}
            scores={k:measure(m) for k,m in models.items()}
            diagnosis=diagnose(row,models,rows[seed,flex,'early'])
            records.append(dict(seed=seed,flex=flex,scores=scores,
                                stored=out['recall'][i]['stored'],diagnosis=diagnosis))
    results=summary(records)
    print(results['passed'])
    for name,s in results['panels'].items():
        print(name, {k:np.round(v['early'],4).tolist() for k,v in s.items()})
    for r in records:
        x=r['diagnosis']
        if x:
            print(r['seed'],r['flex'],x['lost'],round(x['last_up_ms'] or 0),
                  *[round(x[k]) for k in ('error_ms','requested','original_time')],
                  *[round(x['actual_time'][k]) for k in ('reset','recall')],
                  *[round(x[k]) for k in ('rigid','model','actual')])
    (ROOT/'results.json').write_text(json.dumps(dict(results,records=records,hashes=hashes),
                                                allow_nan=False,indent=2)+'\n')
    print('CPU',process_time()-start)


if __name__=='__main__':
    main()
