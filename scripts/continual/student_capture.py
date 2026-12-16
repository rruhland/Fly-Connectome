"""CL307. Collect encoder observations of the CL305 teaching branch only."""
from pathlib import Path
import sys
import os
from time import process_time
from contextlib import contextmanager
import numpy as np
from . import motion_student as actor,redirect_repeat as repeat
from .redirect_repeat import base,job,m,drop,tool,digest,_read,_write,flight,goals

ROOT = Path('artifacts/cl307_motion_student')


def references(ref,u,limits):
    stride,lo,hi = limits[:,:5]
    r = [np.asarray(ref[:5])]
    for cmd in u:
        r.append(np.clip(r[-1]+cmd*stride,lo,hi))
    return np.stack(r)


def public(player,h,offset):
    orig,start,vin = m.setup(player,h)
    pos = flight.initial(player,h)
    target = {}
    for sign in (-1,1):
        v = goals.goal(pos,sign,'gravity')-vin
        target[sign] = v/np.linalg.norm(v)
    refs = references(h['ref'],orig[:start],player.limits)
    return start,orig[:start].copy(),refs[-1],refs[-1]-refs[-2],target


@contextmanager
def environment(slot,files):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    files.update([ROOT/'PROTOCOL.md',Path(__file__),base.motor.BANK,kine.MODEL,drop.optical.DATA,
                  Path('scripts/experimental/tt29_rally_rollout.cpp')])
    files.update(Path(f.__file__) for f in (t,t.A,long,base,base.source,base.motor,base.motor.cam,
          base.motor.path,base.access,base.timing.native,base.timing.advance,base.timing.advance.a,
          tool,tool.half_table,kine,m,actor,flight,goals,drop,drop.skill))
    data = {r['launch']:(s,r['h']) for _,s,r,_,_ in base.source.inputs(files)}
    arm,player = kine.Arm(),base.motor.Motor(False)
    offset = drop.learn(arm,slot)[0]['all']
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,_ = tool.setup(t,core,drop.table.ANGLES[slot]/tool.STEP,files)
    def execute(s,u):
        return base.timing.native.execute(a,sim,long,body,s,14,u)
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            yield arm,player,offset,data,execute
    finally:
        a.close()
        stock.close()


def run(slot):
    start = process_time()
    path = job.ROOT/f'case-{slot}.json.gz'
    files = {path}
    xs = {k:[] for k in actor.ROLES[:3]}
    y,launches = [],[]
    with environment(slot,files) as (arm,player,offset,data,execute):
        for r in _read(path)['rows']:
            s,h = data[r['launch']]
            when,prefix,ref,trend,targets = public(player,h,offset)
            assert when==r['start']
            examples = [v for v in r['trials'] if v['key']=='late_gravity']
            u = np.array([v['u'] for v in examples])
            q,out = execute(s,u)
            sides = tool.half_table.outcome(out['legal'].astype(bool),out['landing'])
            np.testing.assert_array_equal(sides,[v['sides'][0] for v in examples])
            for i,v in enumerate(examples):
                np.testing.assert_array_equal(prefix,u[i,:when])
                refs = references(ref,u[i,when:when+10],player.limits)
                for step in range(len(refs)-1):
                    obs = q[i,when+step]
                    if not np.isfinite(obs).all():
                        break
                    for k in xs:
                        goal = targets[-v['sign'] if k=='reverse' else v['sign']]
                        a,b = actor.sample(arm,player.limits,obs,refs,step,trend,offset,goal,k!='no_encoder')
                        xs[k].append(a)
                    y.append(b)
                    launches.append(r['launch'])
    dest = ROOT/f'practice-{slot}.npz'
    np.savez_compressed(dest,**xs,y=y,launch=launches)
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def model(files):
    samples = []
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'practice-{slot}.npz'
        meta = path.with_suffix('.json')
        files.update([path,meta])
        d = _read(meta)
        assert all(digest(p)==v for p,v in d['pins'].items())
        cpu += d['cpu']
        with np.load(path) as z:
            samples.append(dict(z))
    batch = {k:np.concatenate([v[k] for v in samples]) for k in samples[0]}
    weights = {k:actor.fit(batch[k],batch['y']) for k in actor.ROLES[:3]}
    return weights,set(batch['launch']),len(batch['y']),cpu


if __name__=='__main__':
    run(int(sys.argv[1]))
