"""CL776. Match the added vertical impulse to the original material point's speed."""
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from . import launch_energy as sim, launch_energy_score as source, contact_authority as cap

ROOT=Path('artifacts/cl776_strike_margin')
room=cap.room


class Capture(sim.law('low')):
    def move(self,dt,gravity,previous,current,t):
        v=self.velocity.copy()
        if gravity:
            v[2]-=9.81*sim.play.desk.INTERVAL/20
        p=self.ball+v*dt
        k=len(self.hits)
        super().move(dt,gravity,previous,current,t)
        if k==1 and len(self.hits)==2:
            self.local=current.rotation.T@(p-self.rig.face(current))
            self.nz=current.rotation[2,2]


def speed(world,j):
    prev,now=world.frames[j-1:j+1]
    dt=world.times[j]-world.times[j-1]
    n=now.rotation[:,2]
    delta=world.rig.face(now)-world.rig.face(prev)
    return float((delta@n-(now.rotation@world.local)@(n-prev.rotation[:,2]))/dt)


def measure(a,b,engine):
    world=Capture(sim.motor.prior.rig_for(a['mode'],a['flex'])[0],a['seed'],'drop')
    if a['swap']:
        world.flex.omega*=1.27
    step=sim.motor.prior.exchange(engine,a['sign'],a['swap'])
    for r in a['trace']:
        out=step(a['role'] if r['i']==-15 else None,r['obs'])
        world.advance(r['i'],out.pop('steps'))
        assert all(r[k]==v for k,v in out.items())
    assert world.hits==a['contacts'] and world.end==a['end']
    hit=world.hits[1]
    t=hit['time']
    i=world.times.index(t)
    v=hit['speed']
    assert abs(v-speed(world,i))<1.e-10
    dv=float(b['contacts'][1]['outgoing'][2]-hit['outgoing'][2])/(1.70*float(world.nz))
    top,offset=max((speed(world,j),stamp-t) for j,stamp in enumerate(world.times) if abs(stamp-t)<=.05+1.e-10)
    start=next(j for j,r in enumerate(a['trace']) if r['opening'])
    lead=t-a['trace'][start]['i']/30
    end=int(np.ceil(t*30-1.e-8))+15
    assert end>start>0 and t>lead and a['trace'][start]['obs']['allowed']
    u=np.array([r['issued'][1:4] for r in a['trace']])
    du=np.diff(u,axis=0,prepend=0.)[start:end]
    tilt,lift=room.kernels(t*30+15-np.arange(start,end),world,a['swap'])
    optimistic,narrow=cap.envelope(tilt,lift,u[start-1],du,v,float((tilt*du).sum()))
    assert narrow is not None and narrow>=v-1.e-7
    def pair(row):
        return all(map(room.score.active,row['contacts'][1:3])) and len(row['contacts'])>=3
    change=source.compare(a,b,2)
    return dict(seed=a['seed'],flex=a['flex'],saved=bool(pair(b) and not pair(a)),
                actual=1000*v,target=1000*(v+dv),extra=1000*dv,peak=1000*top,offset=1000*offset,
                opening=1000*lead,ceiling=1000*narrow,free=1000*optimistic,
                rise=1000*hit['rise'],later_write=1000*(change['write']-t),later_motion=1000*(change['motion']-t),
                first_obs=1000*next(r['i']/30-t for r,s in zip(a['trace'],b['trace']) if r['obs']!=s['obs']))


def summarize(rows):
    return dict(n=len(rows),medians={k:median(r[k] for r in rows) for k in rows[0]
                if k not in ('seed','flex','saved')},
                reaches={k:sum(bool(r[k]>=r['target']) for r in rows) for k in ('peak','ceiling','free')},
                earlier=sum(r['offset']<0 for r in rows))


def report():
    records,hashes=source.records(False)
    assert hashes==json.loads((sim.ROOT/'results.json').read_text())['hashes']
    with sim.play.engine(sim.SCRIPT) as engine:
        rows=[measure(a,b,engine) for a,b in zip(records['low'],records['second'],strict=True)]
    return dict(records=rows,all=summarize(rows),saved=summarize([r for r in rows if r['saved']]),
                rigid=summarize([r for r in rows if not r['flex']]),flex=summarize([r for r in rows if r['flex']]))


if __name__=='__main__':
    start=process_time()
    data=report()
    (ROOT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['all'],data['saved'])
    print('CPU',process_time()-start)
