"""Estimate the acceleration of free flight from public wrist-camera tracks."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2121_wrist_impulse as B,tt2180_wrist_motion as H
from .tt4_transfer_trial import _read,_write,_hash

M,E,T = B.M,B.E,B.T
PREVIOUS = B.ROOT
ROOT = Path('artifacts/tt2181_wrist_gravity')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(m.__file__) for m in (B,H,M,E,T)]
    paths.extend([Path(__file__),E.PLAN,H.ROOT/'summary.json',PREVIOUS/'summary.json',T.MODEL])
    paths.extend(E.ROOT/f'{k}-{role}.json.gz' for _,k in E.JOBS for role in E.ROLES)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        method='Use the prior table calibration with TT2000 height and TT1840 '
        'tilt updates. After detecting a wrist reversal, fit vertical '
        'acceleration from 11 subsequent public observations. Carry acceleration '
        'and restitution between historical V W X Y releases. Same wrist-only '
        'camera, survey, actuator limits and physical rig. No intermediate '
        'table sessions. No bounce demonstrations. No first contact change '
        'on V. Compare the historical TT2060 controls. This development '
        'sequence informed the hypothesis.',
        gate='Reach ten on all four with verified public commands and native '
        'traces. Compare flight counts and first rise, separating actual drops.'))


def install(model):
    M.adapt(model)
    step = model.step
    def update(x,q,ref):
        u = step(x,q,ref)
        if x is not None and model.hits and len(model.h)==13:
            h = np.asarray(model.h[2:])
            t = (h[:,0]-model.t)/60
            if t[0]>=-.23:
                g = -2*np.polyfit(t,h[:,3],2)[0]
                if 5<g<15:
                    model.g = float(.25*model.g+.75*g)
        return u
    model.step = update


def report():
    with patch.multiple(B,ROOT=ROOT,PLAN=PLAN,install=install):
        s = B.report()
    for row in s['rows']:
        k = row['key']
        d = _read(ROOT/f'{k}.json.gz')
        row['gravity'] = d['trial']['physics']['gravity']*9.81
        row['error'] = abs(row['state']['g']-row['gravity'])
        row['control'] = {}
        for role in E.ROLES:
            t = _read(E.ROOT/f'{k}-{role}.json.gz')['trial']
            v = [e for e in t['events'] if e['kind']=='bounce']
            n = next((i for i,e in enumerate(v) if e['index']!=i+1),len(v))
            row['control'][role] = dict(ticks=t['ticks'],count=n,first=v[0]['rise'] if n else None)
    return s


if __name__=='__main__':
    with patch.multiple(B,ROOT=ROOT,PLAN=PLAN,install=install,design=design):
        B.run(sys.argv[1])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['rows'])
