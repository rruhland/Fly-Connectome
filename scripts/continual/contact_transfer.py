"""CL455. Keep only the tool estimate across starts on a new release."""
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import os
import sys
import numpy as np
from . import one_contact_trials as lesson
from .one_contact_trials import trials,sim,Load,prior,infer,action

ROOT = Path('artifacts/cl455_contact_transfer')
SOURCES = (1,2,3,5)
ROLES = ('carry','reset','fixed','swapped')


class NewDrop(Load):
    def start(self):
        return (.010,.008,.245),(.012,.016,0.)

    def condition(self):
        return dict(paddle_mass=1.34,strength=.9,gain=.9,delay_steps=2),1


def donor(index,files):
    path = lesson.ROOT/f'apply-{index}.json.gz'
    files.add(path)
    with gzip.open(path) as f:
        d = json.load(f)
    actor,player = infer.attach(d['slow'],action.Apply)
    r = d['record']
    for row,u in zip(r['history'],r['tape']['actions'],strict=True):
        x,q = row[:2]
        cmd = actor.step(None if x is None else np.array(x),np.array(q))
        np.testing.assert_array_equal(np.r_[cmd,0.],u)
        if player.signal:
            assert d['signal']==player.signal
            return player.signal['degrees']
    raise ValueError('No donor signal')


def receiver(role,angle,other):
    if role=='reset':
        return infer.attach(True,action.Apply)[0]
    if role=='fixed':
        return infer.snapshot.restore(slow=True)
    assert role in ('carry','swapped')
    return infer.snapshot.restore(angle if role=='carry' else other,slow=True)


def run(slot):
    sys.setrecursionlimit(6000)
    start = process_time()
    from scripts.experimental import tt19_so101 as body
    from . import achieved_drop as base
    profile = Path(os.environ['WRIST_PROFILE'])
    case = NewDrop('0000',0,32812000)
    twist = lesson.CASES[SOURCES[slot]][0]
    files = {ROOT/'PROTOCOL.md',Path(__file__),infer.snapshot.ROOT/'checkpoint.json',
             infer.snapshot.ROOT/'table.npz',Path(prior.prior.fast.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (infer,infer.snapshot,action,prior,lesson,trials,sim,
                 prior.view,body,infer.reciprocal,prior.prior,prior.prior.fast,base.w.world))
    angle,other = [donor(SOURCES[j],files) for j in (slot,slot^1)]
    with ExitStack() as stack:
        with patch.object(body,'_BLADE_TWIST',body._BLADE_TWIST+np.deg2rad(twist)):
            a,b,guard = trials.worlds(stack,base,case,profile,'shifted')
        stack.enter_context(patch.object(sim,'locate',prior.prior.locate))
        pins = {str(f.resolve().relative_to(Path.cwd())):base.digest(f) for f in files}
        for role in ROLES:
            drivers = [receiver(role,angle,other) for _ in range(2)]
            d = sim.evaluate(a,b,guard,case,*(driver.step for driver in drivers),cap=180)
            print(slot,role,d['stats']['credited'],d['tape']['reason'],flush=True)
            base._write(ROOT/f'{role}-{slot}.json.gz',dict(case=asdict(case),record=d,
                    role=role,pins=pins,twist=twist,rig='shifted',estimates=[angle,other],
                    release=case.start(),condition=case.condition(),profile_sha256=base.digest(profile),
                    cpu=process_time()-start))
            start = process_time()


if __name__=='__main__':
    run(int(sys.argv[1]))
