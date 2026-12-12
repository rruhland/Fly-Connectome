"""Paired short-horizon controls for the wrist plus external bouncing task."""
from pathlib import Path
from dataclasses import asdict
import sys
from unittest.mock import patch
import numpy as np
from . import tt1070_wrist_switch as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1072_switch_controls')
PLAN = ROOT/'protocol.json'
V,W,P,M = C.V,C.W,C.P,C.M
ROLES = ('frozen','empty','cold','still')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(C.PLAN)['pins']
    files = [Path(__file__),Path(C.__file__),C.PLAN,C.ROOT/'summary.json']
    source = _read(C.ROOT/'summary.json')
    for f,h in source['files'].items():
        if 'hybrid' in f:
            assert _hash(C.ROOT/f)==h
            files.append(C.ROOT/f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.SCREEN,seeds=_read(C.PLAN)['seeds'][:2],
        roles=ROLES,cap=210,method='Historical paired first two TT1070 hybrid releases '
        'per profile. Evaluate 210 commands. Continue all surviving first drops through 420 controls to equalize the second release setup. '
        'Replay scores from the corresponding prefix for the deployed model. '
        'Frozen uses all prior knowledge without updates. Empty learns '
        'restitution from neutral 0.5 but keeps the calibrated arm. Cold '
        'shares the controller and nominal robot topology but has no '
        'table tennis data, no learned lag, no fitted dimensions and '
        'neutral restitution. Still holds the reference at reset. '
        'Carry memory between releases, reset between profiles and roles. '
        'All comparisons are censored if alive. More bounces can reflect '
        'a lower flight so compare survival before raw counts.',
        gate='Compare 210-step survivals and completed bounces versus '
        'each control. Give no extra credit for tall or short flights. '
        'No online advantage claim unless at least two more survivals '
        'than frozen, no transfer advantage claim without two more '
        'than cold and at least one first-release advantage.'))
    print(_hash(PLAN))


class Nominal:
    """Rough isotropic 25 cm arm prior at a horizontal home, no learned samples."""
    def __init__(self):
        self.base = None
        self.motion = None

    def tangent(self,q):
        return np.array([[.25,0,0,0,0],[0,.25,.125,0,0],[0,-.25,-.25,-.25,0],
                         [0,0,0,0,-1],[0,1,1,1,0],[0,0,0,0,0]])

    def pose(self,q):
        if self.base is None:
            self.base = q[:5].copy()
        return (np.r_[W.CENTER,0.,0.,1.]+self.tangent(q)@(q[:5]-self.base))[None]


def run(profile):
    p = _read(PLAN)
    assert profile in p['profiles']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    w = V.WristWorld(view='hybrid',physics=asdict(P.PROFILES[profile]))
    try:
        for role in p['roles']:
            with patch.object(M.T.A,'Arm',Nominal if role=='cold' else M.T.A.Arm), \
                    patch.object(M,'lag',(lambda *args:0.) if role=='cold' else M.lag):
                cls = M.T.KeepUp if role=='still' else M.Oscillator
                m = cls(w.limits,W.CENTER,W.RISE,'empty' if role=='cold' else role)
                for i,seed in enumerate(p['seeds']):
                    f = ROOT/f'{profile}-{role}-{i}.json.gz'
                    z = C.B.play(w,m,seed,420 if i==0 else p['cap'])
                    z.update(profile=profile,role=role,protocol=_hash(PLAN))
                    if f.exists():
                        old = _read(f)
                        assert all(old[k]==z[k] for k in z if k!='cpu')
                    else:
                        _write(f,z)
                    print(profile,role,i,w.score,w.ticks,w.reason,flush=True)
    finally:
        w.close()


def report():
    p = _read(PLAN)
    files,rows = {},[]
    for profile in p['profiles']:
        for role in ('carry',*ROLES):
            last = None
            for i,seed in enumerate(p['seeds']):
                if role=='carry':
                    f = C.ROOT/f'{profile}-hybrid-{i}.json.gz'
                else:
                    f = ROOT/f'{profile}-{role}-{i}.json.gz'
                z = _read(f)
                r = z['trial']
                assert z['protocol']==_hash(C.PLAN if role=='carry' else PLAN)
                assert r['seed']==seed and (last is None or last==z['before'])
                last = z['after']
                files[str(f)] = _hash(f)
                rows.append(dict(profile=profile,role=role,i=i,
                    paid=sum(e['kind']=='bounce' and e['time']<=p['cap']/60+1e-7 for e in r['events']),
                    survived=bool(r['ticks']>p['cap'] or z['censored'])))
    print(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
