"""CL361. Account for a noisy observation direction in the optical regression."""
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from . import archive_trials as archive,separate_surprises as separation,live_warning as live
from .archive_trials import memory,source,center,motor,_read,_write,digest
from .error_archive import surface

ROOT = Path('artifacts/cl361_credit_direction')
NAMES = ('direction','actual','separate','robust','latest','frozen','clean')
LEVELS = (24,24,53,65)


def information(x,y,revision):
    # (I + rev rev^T)^-1 via Sherman-Morrison, applied to the information update.
    scaled = x.T@revision/(1.+revision@revision)
    left = x.T-np.outer(scaled,revision)
    return left@x,left@y


class Direction:
    def __init__(self):
        self.memory = surface.Memory()

    def write(self,d,e,revision):
        x,y = memory.normalized(d,e)
        z = revision[surface.INDEX]/surface.SCALE
        a,b = information(x,y,z)
        m = self.memory
        m.precision += a
        m.total += b
        m.n += 1


class State:
    def __init__(self):
        self.learned = Direction()
        self.controls = {n:separation.Memory(n) for n in ('actual','robust','separate')}
        self.controls.update(latest=separation.policy.Stream('last'),
                             clean=separation.policy.Stream('empirical'))

    def read(self):
        def theta(m):
            return np.linalg.solve(m.precision,m.total)
        return dict(direction=theta(self.learned.memory),frozen=np.zeros(2),
                    **{k:theta(c.memory) for k,c in self.controls.items()})

    def observe(self,f,d,label,track,seed=False):
        start = perf_counter_ns()
        revision = separation.transient(track)
        self.learned.write(d,label-f,revision)
        ns = perf_counter_ns()-start
        for k,m in self.controls.items():
            if k=='clean' and seed:
                continue
            if k in ('clean','latest'):
                m.write(f,d,label,None)
            else:
                m.update(f,d,label,track)
        return ns,revision.tolist()


def load(files,path):
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def initialize(slot,player,state,files):
    if slot>=2:
        return None
    if slot==0:
        g = load(files,live.ROOT/'carry/live-2.json.gz')['games'][5]
    else:
        g = load(files,separation.source.ROOT/'outbound/live-3.json.gz')['games'][0]
    p, = g['points']
    assert p['card']['id']==(13000,15198)[slot]
    t = g['requests'][2]['tick']
    track = [r[1] for r in p['obs'][t:]]
    f,d = surface.forecast(player,dict(x=track[0]))
    tick,y = memory.motor.cam.measurement(track)
    ns,revision = state.observe(f,d,y,track[:tick+1],True)
    return dict(id=p['card']['id'],tick=t,label_tick=tick,ns=ns,error=(y-f).tolist(),revision=revision)


def examples(slot,files):
    level = LEVELS[slot]
    base = {r['launch']:(s,tracks['regular']) for _,s,r,_,tracks in source.inputs(files)}
    if slot>=2:
        offset = 2 if level==53 else 0
        sensor = {r['launch']:r['track'] for k in range(offset,offset+2)
                  for r in load(files,memory.changed.ROOT/f'live-{k}.json.gz')['rows']}
    for i,(launch,h,labels) in enumerate(memory.inputs(files)):
        if launch==15198:
            continue
        assert launch!=13000
        s,regular = base[launch]
        track = regular if level==24 else sensor[launch]
        tick,y = labels[level]
        assert track[0]==h['x']
        check,z = memory.motor.cam.measurement(track)
        assert check==tick and np.array_equal(z,y)
        yield s,h,i,launch,track[:tick+1],y


def stream(slot,files,arm,player):
    shift = motor.job.load_shift()
    state = State()
    seed = initialize(slot,player,state,files)
    for s,h,i,launch,track,y in examples(slot,files):
        f,d = surface.forecast(player,h)
        signs = (-1,1)[i%2]
        estimates = state.read()
        commands = []
        for name in NAMES:
            theta = estimates[name]
            x = f+d@theta
            q,v,t = motor.actor.request(player,arm,h,f,x,theta,'empirical',signs)
            delta = motor.change(arm,shift,x,q,v,t,player.limits,signs)[-1]
            commands.append(motor.actor.movement(player,q+delta[:5],v,t+delta[5],h['ref']))
        meta = dict(i=i,launch=launch,sign=signs,tick=len(track)-1,theta={k:v.tolist() for k,v in estimates.items()})
        meta["ns"],meta["revision"] = state.observe(f,d,y,track)
        yield s,meta,np.stack(commands),seed
