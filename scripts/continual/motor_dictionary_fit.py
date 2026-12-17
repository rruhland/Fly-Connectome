"""CL390. Ordinary command exploration and one separate query per interface."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np
from . import motor_dictionary as learn,active_probe_trials as source,joint_coupling_trials as job
from .joint_coupling_trials import _read,_write,digest

ROOT = Path('artifacts/cl390_motor_dictionary')
NAMES = ('ordinary','positive','negative')


def maps(prior,examples):
    baseline = prior['prior']['counts']
    model = learn.Dictionary(baseline,[x['counts'] for x in examples])
    return [model.read(prior[k]['counts']) for k in NAMES]


def report():
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    start = process_time()
    from . import unassisted as game
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt29_arm_clearance as clearance
    path = source.ROOT/'results.json'
    original = _read(path)
    assert original['passed'] and all(digest(k)==v for k,v in original['pins'].items())
    files = {Path(__file__),ROOT/'PROTOCOL.md',path,Path(learn.__file__),Path(game.__file__),
             *map(Path,original['pins'])}
    p = _read(source.HISTORY)['games'][0]['points'][0]
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    limits = np.load(game.motor.BANK)['limits'][:,:5]
    examples = []
    with (game.cap.opening.live.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (a,cad),patch.object(w.N,'S',far),w.N.course(a),
          w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        guard = clearance.ArmClearance(cad.model)
        assert cad.model.geom('cl026_support').id in guard.second
        for mix in learn.variants():
            # The ordinary interface receives a deliberately varied movement.
            # capture applies the authored mix to the reference probe.
            examples.append(source.capture(a,guard,w.W.motor.MP.FAR_COMMAND,p,
                   np.asarray(ready[:5]),limits,mix,False))
    prior = original['rows']
    estimates = maps(prior,examples)
    desired = np.stack([r['issued'][1] for r in _read(source.TAPES)['rows']])
    drift = max(abs(np.array(r['counts'][-1])-prior['idle']['counts'][-1]).max() for r in examples)
    checks = dict(no_clipping=all(not r['clipped'] for r in examples),
                  clear=all(not r['violations'] for r in examples),settled=int(drift)<=2)
    grade = []
    for k,m,sign in zip(NAMES,estimates,(0,1,-1),strict=True):
        variants = dict(primary=m,polar=learn.polar(m),static=np.asarray(prior[k]['estimate']),
                        static_polar=learn.polar(np.array(prior[k]['estimate'])))
        score = {role:source.probe.delivery_score(desired,M,job.interface(sign))['rms']
                   for role,M in variants.items()}
        if sign:
            checks[k] = score['primary']<score['static']
        grade.append(score)
    return dict(examples=examples,estimates=np.stack(estimates).tolist(),rms=grade,drift=int(drift),
               checks=checks,passed=all(checks.values()),cpu=process_time()-start,
               pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'fit.json.gz',d)
    print(d['checks'],d['rms'],d['cpu'],d['drift'])
