"""First switch to paddle bouncing after table tennis. Independent physics resets."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tt1067_return_skill as M, tt1060_bounce_world as W, tt1075_held_physics as P
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1068_first_switch')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','still','frozen','empty')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,W,P,M.A,M.C)]
    files += [Path(__file__),M.A.MODEL,M.C.MODEL,M.C.PLAN,M.A.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,profiles=P.SCREEN,seeds=P.SCREEN_SEEDS[:3],cap=600,
        method='First switch. No ball bouncing training before the learner starts. '
        'The player has a specified return goal and direct control law. The '
        'rotary body came from prior TT395 table tennis encoders and images, '
        'restitution from TT905. Each hidden physics setting gets a separate '
        'copy with no shared bounce data. Three matched releases with continuous '
        'updates. Frozen keeps table tennis predictions. Empty shares body '
        'but starts with neutral collision coefficient and learns. Still holds '
        'references. Initial external stereo control. Explicitly censor at '
        '600 commands. Run changed profiles separately from nominal.',
        gate='Inspect every first release, trial sequence, reference holding '
        'and both model controls. For an encouraging initial result require '
        'a longer first flight sequence than still on both different physics '
        'settings, and a larger total than still on all three. Never infer '
        'real hardware success. Reserve TT1075 confirmation releases.'))
    print(_hash(PLAN))


def play(w,m,seed,cap):
    w.reset(seed)
    m.reset()
    before = m.state()
    t = process_time()
    history = []
    for i in range(cap):
        x,q,r = w.observe()
        history.append([None if x is None else x.tolist(),q.tolist(),r.tolist()])
        if w.step(m.step(x,q,r)):
            break
    return dict(before=before,after=m.state(),observed=m.hits,history=history,trial=w.record(),
                censored=bool(w.ticks>=cap and not w.reason),cpu=process_time()-t)


def run(name):
    p = _read(PLAN)
    assert name in p['profiles'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    w = P.make_world(name)
    try:
        models = {r:M.KeepUp(w.limits,W.CENTER,W.RISE,r) for r in ROLES}
        for i,seed in enumerate(p['seeds']):
            for role,m in models.items():
                f = ROOT/f'{name}-{role}-{i}.json.gz'
                z = play(w,m,seed,p['cap'])
                z.update(profile=name,role=role,protocol=_hash(PLAN))
                if f.exists():
                    old = _read(f)
                    assert all(old[k]==z[k] for k in z if k!='cpu')
                else:
                    _write(f,z)
                print(name,role,i,w.score,w.ticks,w.reason,z['after'],flush=True)
    finally:
        w.close()


def report():
    p = _read(PLAN)
    files = {}
    scores = {}
    for name in p['profiles']:
        scores[name] = {}
        for role in p['roles']:
            rows = []
            end = None
            for i,seed in enumerate(p['seeds']):
                f = ROOT/f'{name}-{role}-{i}.json.gz'
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['trial']['seed']==seed
                assert end is None or z['before']==end
                end = z['after']
                rows.append([z['trial']['score'],z['censored']])
                files[f.name] = _hash(f)
            scores[name][role] = rows
        print(name,scores[name])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,scores=scores))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
