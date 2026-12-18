"""Produce a local-only two-camera dry run from two pinned development drops."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import sys
from unittest.mock import patch
import numpy as np
from . import direct_drop as study,ball_effect_score as score
from .direct_drop import trials,design,sim


def run(i,root):
    base,arm,models,effects,profile,files = trials.setup(study.ROOT/'PROTOCOL.md')
    raw = score.load(study.ROOT/f'online-{i}.json.gz')
    assert profile and base.digest(profile)==raw['profile_sha256']
    case = design.Case(**raw['case'])
    root.mkdir(parents=True,exist_ok=True)
    def lens(c):
        return dict(eye=c.eye.tolist(),rotation=c.rotation.tolist(),focal=float(c.focal))
    with ExitStack() as stack:
        a,b,guard = trials.worlds(stack,base,case,profile)
        frames = []
        original = sim.observe
        def capture(world,*args):
            current = world.rgb()
            tick = len(frames)*2
            np.save(root/f'{tick}.npy',np.stack([current[k] for k in ('left','wrist')]))
            t = round(tick*1.e9/60)
            ready = round((tick+case.condition()[1])*1.e9/60)
            frames.append(dict(outside_ns=t,wrist_ns=t,encoder_ns=t,ready_ns=ready,
                 outside=lens(world._lenses['left']),wrist=lens(world._wrist.at(world.arena.joints)),
                 file=f'{tick}.npy'))
            with patch.object(world,'rgb',return_value=current):
                return original(world,*args)
        with patch.object(sim,'observe',capture):
            players = [study.build('online',np.asarray(a.limits),arm,models,effects) for _ in range(2)]
            d = sim.evaluate(a,b,guard,case,*players,cap=180)
        for key in ('pair_sha256','views','tape'):
            assert d[key]==raw['record'][key]
        (root/'frames.json').write_text(json.dumps(frames))
        print(root,len(frames),d['pair_sha256'])


if __name__=='__main__':
    run(int(sys.argv[1]),Path(sys.argv[2]))
