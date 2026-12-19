"""CL633. Rank simulated optical adjustments with fixed-arm visible-ball checks."""
from contextlib import ExitStack
from dataclasses import replace
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import effort_match as prior, async_views as detect, six_seconds as study
from .effort_match import worker,digest,trial,start

ROOT = Path('artifacts/cl633_wrist_pitch')
FIT = ROOT/'held.json'
PITCHES = tuple(range(-12,25,6))
HEIGHTS = (.08,.14,.21,.26,.31)
OFFSETS = ((.016,.009),(-.016,-.009))
ROLES = ('aligned','half')


def adjusted(rig,delta):
    x,y,z = rig.wrist_deg
    return replace(rig,wrist_deg=(x+delta,y,z))


def rank(tests,delta):
    margins = [v for group in tests for v in group['held']]
    errors = sum(v is None for v in margins)+len(margins)*sum(t['blank'] for t in tests)
    return (-errors,min((v for v in margins if v is not None),default=-1.),-abs(delta))


def inspect(index,delta,profile,offsets):
    from . import achieved_drop as base
    from scripts.experimental import tt19_so101 as arm,tt1060_bounce_world as env
    tag,roll,(_,params) = prior.condition(2*index)
    case = (study.sim.design.Case,study.Changed)[index]('0000',0,32818000+index)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(study.sim.drop_views.RIGS,{tag:adjusted(prior.RIGS[index],delta)}))
        stack.enter_context(patch.object(type(case),'condition',lambda _:params))
        with patch.object(arm,'_BLADE_TWIST',arm._BLADE_TWIST+np.deg2rad(roll)):
            world,_,_ = study.trials.worlds(stack,base,case,profile,tag)
        def pair(offset):
            def position():
                world.arena.ball[:] = env.CENTER+offset
                world.arena.velocity[:] = 0.
            with patch.object(world.arena,'_opening',position):
                world.reset(case.seed)
            frames = world.rgb()
            return [detect.sight(frames[k]) for k in ('left','wrist')]
        blank = any(v is not None for v in pair((6.,6.,6.)))
        margins = []
        for x,y in offsets:
            for z in HEIGHTS:
                outer,wrist = pair((x,y,z))
                if wrist is None or outer is None:
                    margins.append(None)
                else:
                    u,v = wrist.center
                    margins.append(round(float(min(u,v,639-u,479-v)-wrist.radius),2))
        return dict(blank=blank,held=margins)


def survey():
    from . import achieved_drop as base
    from scripts.experimental import tt19_so101 as arm,tt1060_bounce_world as env
    begin = process_time()
    profile = Path(os.environ['WRIST_PROFILE'])
    source = prior.ROOT/'half-0.json.gz'
    assert digest(profile)==worker._read(source)['profile_sha256']
    files = {Path(__file__),ROOT/'PROTOCOL.md',source,Path(detect.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (study,study.sim,study.trials,study.sim.drop_views,trial,
        prior,detect,detect.fast_white,arm,env,base,base.w.world))
    rows = []
    for delta in PITCHES:
        tests = [inspect(i,delta,profile,[(0.,0.)]) for i in range(2)]
        rows.append(dict(delta=delta,tests=tests,rank=rank(tests,delta)))
        print(delta,tests,rows[-1]['rank'],flush=True)
    best = max(rows,key=lambda r:r['rank'])
    orig = next(r for r in rows if not r['delta'])
    check = [dict(delta=k,tests=[inspect(i,k,profile,OFFSETS) for i in range(2)])
             for k in dict.fromkeys((0,best['delta']))]
    advance = best['rank']>orig['rank'] and not any(r['blank'] for r in best['tests']+check[-1]['tests'])
    print(best['delta'],advance,check,flush=True)
    worker._write(FIT,dict(rows=rows,check=check,advance=advance,delta=best['delta'],
        cpu=process_time()-begin,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


def run(i):
    d = worker._read(FIT)
    assert d['advance'] and all(digest(k)==v for k,v in d['pins'].items())
    rigs = tuple(adjusted(r,d['delta']) for r in prior.RIGS)
    files = (Path(__file__),ROOT/'PROTOCOL.md',FIT,Path(prior.__file__),Path(trial.__file__))
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,i,rigs,prior.condition,ROLES,trial.transform,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    k = int(sys.argv[1])
    survey() if k<0 else run(k)
