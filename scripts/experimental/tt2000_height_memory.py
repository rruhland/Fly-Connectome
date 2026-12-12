"""Use the wrist's post-impact observations to adapt the next vertical stroke."""
from contextlib import contextmanager
from dataclasses import asdict,replace
from pathlib import Path
import sys
from unittest.mock import patch
from statistics import mean
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1972_wrist_stress as S,tt1992_rebound_transfer as W
from .tt4_transfer_trial import _read,_write,_hash

A,T = S.A,S.T
ROOT = Path('artifacts/tt2000_height_memory')
PLAN = ROOT/'protocol.json'
PROFILES = dict(
    R=replace(S.PROFILES['M'],gravity=.89,stiffness=.85,bearing_deg=56.,mean_mps=.52),
    S=replace(S.PROFILES['N'],gravity=1.12,stiffness=1.23,bearing_deg=265.,mean_mps=.54),
    T=replace(S.PROFILES['O'],mass=1.13,damping=1.38,bearing_deg=101.,mean_mps=.63),
    U=replace(S.PROFILES['Q'],mass=.86,damping=.88,bearing_deg=244.,mean_mps=.71))
JOBS = list(zip(range(2000121201,2000121205),PROFILES,strict=True))
ROLES = ['motor','static','assumed','cold']
base = T.player


def design():
    ROOT.mkdir()
    p = _read(T.PLAN)
    for f in (T.PLAN,Path(__file__),Path(A.__file__),Path(S.__file__),Path(W.__file__),
              W.fit.ROOT/'ungraded.json',Path(W.fit.__file__),W.ROOT/'summary.json'):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,roles=ROLES,
        wrist=W.response()[0],method='Four new hidden dynamics and wrist releases. All get '
        'TT1970 motor and TT1840 tilt updates. Motor starts from TT1991 wrist estimate and '
        'adapts effective restitution using optical rise. Static freezes it. Assumed '
        'holds .8 as TT1972. Cold starts at .5 and makes the identical rise update. '
        'Each starts empty of bounce experience. Cap 270 commands. Score consecutive '
        'verified flights. Report every endpoint and optical correction.',
        gate='Require at least three ten-flight runs, no lost ten-flight run vs static, '
        'and 20 percent lower absolute rise error over matched flights 2 through 10 '
        'vs static. Test earlier experience by ten-flight runs and first-rise error '
        'vs cold. No survival claim for additional bounces in censored runs.')
    _write(PLAN,p)


def adapt(model):
    step = model.step
    def update(x,q,ref):
        n = len(model.updates)
        u = step(x,q,ref)
        if len(model.updates)>n:
            i = model.hits[-1][0]
            h = max(p[3] for p in model.h)-model.memory[i][2]-.026
            # Takeoff speed scales with sqrt(rise). Excess speed calls for
            # a larger estimated response and a weaker subsequent pulse.
            delta = .25*(np.sqrt(max(.01,h)/model.rise)-1.)
            model.e = float(np.clip(model.e+np.clip(delta,-.08,.08),.45,1.1))
            model.trials += 1
            model.updates[-1].update(rise=float(h),estimate=model.e)
        return u
    model.step = update


def player(nominal,limits,lens,role):
    assert role in ROLES
    actor = base(nominal,limits,lens,'motor')
    actor.bounce.e = dict(assumed=.8,cold=.5).get(role,W.response()[0])
    if role in ('motor','cold'):
        adapt(actor.bounce)
    return actor


@contextmanager
def study():
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,PROFILES=PROFILES,JOBS=JOBS,ROLES=ROLES,player=player):
        yield


def report():
    with study():
        result = A.report()
    paired = {k:[] for k in ('motor','static')}
    for row in result['rows']:
        key = row['profile']
        for role in ROLES:
            tape = _read(ROOT/f'{key}-{role}.json.gz')
            row[role]['final'] = tape['state']
            if role=='motor':
                lens = A.F.calibrate()['checkpoint']
                with study():
                    row[role]['history'] = A.replay(tape,lens,role)
                assert tape['state']['trials']==len(row[role]['history'])
                first = next((e['step'] for e in tape['trial']['events'] if e['kind']=='bounce'),None)
        if first is not None:
            changed = row['static']['first_difference']
            assert changed is None or changed>=first
        common = min(10,row['motor']['count'],row['static']['count'])
        for k,v in paired.items():
            v.extend(abs(h-A.P.S.W.RISE*1000) for h in row[k]['rises'][1:common])
    result['matched'] = {k:mean(v) if v else None for k,v in paired.items()}
    result['pairs'] = len(paired['motor'])
    result['passed'] = bool(result['pairs'] and result['stats']['motor']['ten']>=3
        and all(r['motor']['count']>=10 or r['static']['count']<10 for r in result['rows'])
        and result['matched']['motor']<=.8*result['matched']['static'])
    return result


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    elif sys.argv[1]=='run':
        with study():
            T.run(sys.argv[2])
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['matched'],s['passed'])
