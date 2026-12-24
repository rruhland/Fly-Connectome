"""CL760. Offline, fixed-impact speed envelopes. Never imported by the controller."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from scipy.optimize import linprog
from . import crossing_room as room, tool_prior as source, exposure_score

ROOT=Path('artifacts/cl760_contact_authority')
LEADS=(167,100,67)


def needed(hit,normal,elasticity,height):
    # Same incoming state. Change in vertical launch speed per unit of
    # additional upward normal speed is (1+e) n_z under this collision law.
    return hit['speed']+(np.sqrt(2*room.G*height)-hit['outgoing'][2])/((1+elasticity)*normal[2])


def envelope(tilt,lift,previous,actual,measured,aim):
    n=len(lift)
    total=np.kron(np.tril(np.ones((n,n))),np.eye(3))
    a=np.vstack((total,-total))
    b=room.LIMIT+np.tile(previous,n*2)*np.repeat([-1.,1.],3*n)
    base=measured-lift.ravel()@actual.ravel()

    def top(a,b):
        result=linprog(-lift.ravel(),A_ub=a,b_ub=b,bounds=(-8*room.TICK,8*room.TICK),method='highs')
        if result.status==2:
            return None
        assert result.success
        return float(base-result.fun)
    best=top(a,b)
    assert best is not None and best+1.e-7>=measured
    narrow=None
    if aim is not None:
        u=tilt.ravel()
        narrow=top(np.vstack((a,u,-u)),np.r_[b,1+aim,1-aim])
        assert narrow is None or best>=narrow-1.e-7
    return best,narrow


def examine(row,engine):
    rig=room.old.rig_for(row['mode'],row['flex'])[0]
    world=room.Account(rig,row['seed'],'drop')
    world.flex.omega*=1.27 if row['swap'] else 1.
    step=room.old.exchange(engine,row['sign'],row['swap'])
    for j,r in enumerate(row['trace']):
        out=step(row['role'] if j==0 else None,r['obs'])
        world.advance(r['i'],out.pop('steps'))
        assert all(r[k]==v for k,v in out.items())
        if len(world.hits)>=5:
            break
    assert world.hits[:4]==row['contacts'][:4]
    u=np.array([r['issued'][1:4] for r in row['trace']])
    du=np.diff(u,axis=0,prepend=0.)
    for m,hit in enumerate(world.hits[1:4],1):
        t=hit['time']
        event=world.events[m]
        assert not event['miss'] and event['t']==t
        need=needed(hit,event['normal'],world.elasticity,.16)
        low=max(.0500001,needed(hit,event['normal'],world.elasticity,.045))
        end=int(np.ceil(t*30-1.e-8))+15
        tilt,lift=room.kernels(t*30+15-np.arange(end),world,row['swap'])
        v=hit['speed']
        for lead in LEADS:
            j=int(np.floor((t-lead/1000)*30+1.e-9))+15
            read=row['trace'][j]
            # Do not change a reference issued before the preceding impact.
            start=max(j,int(np.ceil(world.hits[m-1]['time']*30-1.e-8))+15)
            ask=read.get('readout') if j==start and not read['stopped'] else None
            aim=None if ask is None else ask['aim']-float((tilt[:start]*du[:start]).sum())
            if end<=start:
                best,narrow=v,None
            else:
                best,narrow=envelope(tilt[start:],lift[start:],u[start-1],du[start:end],v,aim)
            err=None if ask is None else 1000*((read['i']+ask['h'])/30-t)
            yield dict(seed=row['seed'],role=row['role'],flex=row['flex'],mode=row['mode'],
                       impact=m+1,lead=lead,after_previous=j==start,
                       before_mm=1000*world.hits[m-1]['rise'],active=bool(exposure_score.active(hit)),
                       actual=v,target=float(need),minimum=float(low),best=best,narrow=narrow,
                       request=None if ask is None else ask['speed'],error_ms=err)


def summarize(rows):
    live=[r for r in rows if r['request'] is not None]
    fails=[r for r in rows if not r['active']]
    def mid(v):
        return median(v) if v else None
    return dict(n=len(rows),active=len(rows)-len(fails),could_pass=sum(r['best']>=r['minimum'] for r in fails),
                could_target=sum(r['best']>=r['target'] for r in rows),live=len(live),
                near_aim=sum(r['narrow'] is not None for r in live),
                aim_target=sum(r['narrow'] is not None and r['narrow']>=r['target'] for r in live),
                request_excess=sum(r['request']>r['best'] for r in live),
                timing_mae_ms=mid([abs(r['error_ms']) for r in live]),
                speed_mae=mid([abs(r['target']-r['request']) for r in live]),
                speed_bias=mid([r['request']-r['target'] for r in live]),
                actual=mid([r['actual'] for r in rows]),best=mid([r['best'] for r in rows]),
                target=mid([r['target'] for r in rows]))


def results(rows):
    groups={'all':rows,'opening':[r for r in rows if r['impact']<=3]}
    for name in ('impact','role','mode','flex'):
        for value in sorted({r[name] for r in rows}):
            groups[f'{name}_{value}']=[r for r in rows if r[name]==value]
    for key,test in [('low',True),('high',False)]:
        groups[key]=[r for r in rows if (r['before_mm']<100)==test]
    return {k:{str(ms):summarize([r for r in g if r['lead']==ms]) for ms in LEADS}
            for k,g in groups.items()}


def main():
    start=process_time()
    expected=json.loads((source.ROOT/'results.json').read_text())['hashes']
    rows=[]
    with room.play.engine(source.SCRIPT) as engine:
        for p,h in expected.items():
            assert sha256(Path(p).read_bytes()).hexdigest()==h
            for r in room.play.read(Path(p)):
                if r['role'] in ('drift','mean'):
                    rows.extend(examine(r,engine))
    panel=results(rows)
    result=dict(scores=panel,records=rows,hashes=expected)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,s in panel.items():
        print(k,*[[ms,*[round(v,3) if v is not None else None for v in g.values()]] for ms,g in s.items()])
    print('Python CPU',process_time()-start)


if __name__=='__main__':
    main()
