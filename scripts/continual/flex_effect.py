"""CL1037. Isolate blade bending from the grip, drive, room and movement."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from . import changing_clock as run,recalled_lesson as old
from .changing_clock import sim,play
from .camera_carry_score import load,score

ROOT = Path('artifacts/cl1037_flex_effect')


def crossed(world,altered,time):
    # Evaluate only the difference of velocities at one position and time.
    # The ball-dependent term cancels at fixed position and normal.
    i = world.times.index(time)
    f0,f = [world.sample(t) for t in world.times[i-1:i+1]]
    n0,n = f0.rotation[:,2],f.rotation[:,2]
    a,b = [altered.rig.face(p)-world.rig.face(p) for p in (f0,f)]
    dt = time-world.times[i-1]
    return float(((b-a)@n+b@(n-n0))/dt)


def metrics(w):
    hits = w.hits
    def active(h):
        return h['speed']>.05 and h['rise']>=.045
    return dict(pair=len(hits)>=3 and all(map(active,hits[1:3])),
                second=hits[1]['speed']*1000 if len(hits)>1 else None,
                rise=hits[1]['rise']*1000 if len(hits)>1 else None,
                third=hits[2]['speed']*1000 if len(hits)>2 else None,
                gap=1000*(hits[2]['time']-hits[1]['time']) if len(hits)>2 else None)


def replay(m,k,g):
    rows = [r for r in sim.play.read(m.path(g)) if r['role']==k]
    commands = [t for r in rows for t in old.chain(r)]
    header = dict(pause=True,commands=[t['issued'] for t in commands],sign=rows[0]['sign'],
                  mechanics=play.job.run.alternate(g))
    with sim.play.engine(play.SCRIPT) as engine:
        tape = engine(header,None)['warm']
    assert all(a['issued']==b['issued'] and a['measured']==b['measured']
               for a,b in zip(tape,commands,strict=True))
    tape = iter(tape)
    last = None
    data = []
    for r,item in zip(rows,m.offers(g),strict=True):
        (key,level,angle,j),place,wrist,offset = item
        with play.view(g,key,place,wrist,offset),play.previous.ready.panel.mount(angle,level):
            rig,_ = sim.motor.prior.rig_for(key['mode'],key['flex'])
            assert not key['swap'] and rig.blade_gain==.65*int(key['flex'])
            def world(rig):
                return sim.play.desk.World(rig,key['seed'],'drop')
            w = world(rig)
            w.kind = 'empty'
            first = -55-len(r['warm'])
            if last is None:
                w.times[0] = first/30
            else:
                play.transfer(last,w,first/30)
            for i in range(first,-15):
                w.advance(i,next(tape)['steps'])
            a,b = [world(replace(rig,blade_gain=gain)) for gain in (0.,.65)]
            for v in (a,b):
                play.transfer(w,v,-.5)
                v.frames[-1] = replace(v.frames[-1],ball=v.start,fingers=v.start)
            for i in range(-15,60):
                steps = next(tape)['steps']
                a.advance(i,steps)
                b.advance(i,steps)
            last,other = (b,a) if key['flex'] else (a,b)
            assert last.hits==r['contacts'] and last.end==r['end'],r['seed']
            if level is None:
                assert not last.hits and not other.hits
                continue
            sign = -1 if key['flex'] else 1
            direct = [1000*sign*crossed(last,other,h['time']) for h in last.hits[:3]]
            data.append(dict(seed=r['seed'],g=g,level=level,original=key['flex'],origin=sum(r['prefix']['origin'][1:4]),
                             started=any(t['started'] for t in r['trace']),rigid=metrics(a),flex=metrics(b),direct=direct))
    assert next(tape,None) is None
    return data


def session(g):
    start = process_time()
    return {m.ROOT.name:replay(m,k,g) for m,k in ((run.source,'nearest'),(run,'adapt'))},process_time()-start


def summary(rows):
    def mid(values):
        return median(values) if values else None
    def contrasts(k):
        values = [r['flex'][k]-r['rigid'][k] for r in rows if all(r[x][k] is not None for x in ('rigid','flex'))]
        return dict(n=len(values),median=mid(values),negative=sum(bool(x<0) for x in values))
    third = [r for r in rows if len(r['direct'])==3 and all(r[x]['third'] is not None for x in ('rigid','flex'))]
    return dict(n=len(rows),rigid=sum(r['rigid']['pair'] for r in rows),flex=sum(r['flex']['pair'] for r in rows),
                losses=[r['seed'] for r in rows if r['rigid']['pair'] and not r['flex']['pair']],
                gains=[r['seed'] for r in rows if r['flex']['pair'] and not r['rigid']['pair']],
                **{k:contrasts(k) for k in ('second','rise','gap','third')},
                direct=mid([r['direct'][2] for r in third]),
                path=mid([r['flex']['third']-r['rigid']['third']-r['direct'][2] for r in third]))


def grade(data):
    parts = {}
    for level in (.74,.83):
        rows = [r for r in data if r['level']==level]
        active = [r for r in rows if r['started']]
        parts[str(level)] = dict(all=summary(rows),active=summary(active),
             by_origin=[summary([r for r in active if np.sign(r['origin'])==v]) for v in (-1,0,1)],
             by_source=[summary([r for r in active if r['original']==v]) for v in (False,True)])
    return parts


def main():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(old.__file__),Path(sim.play.desk.__file__)}
    for m in (run.source,run):
        ref = load(m.ROOT/'results.json',files)
        files.update(map(Path,ref['pins']))
    with ProcessPoolExecutor(4) as pool:
        sets,cpu = zip(*pool.map(session,range(4)))
    data = {k:sum([v[k] for v in sets],[]) for k in sets[0]}
    result = dict(data=data,parts={k:grade(v) for k,v in data.items()},cpu=sum(cpu)+process_time()-start,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k,v in result['parts'].items():
        for level,datum in v.items():
            print(k,level,datum['active'])
    print(result['cpu'])


if __name__=='__main__':
    main()
