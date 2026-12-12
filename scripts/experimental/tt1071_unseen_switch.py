"""Longer first-drop transfer to two held-out physical configurations."""
from pathlib import Path
from dataclasses import asdict
import sys
import numpy as np
from . import tt1070_wrist_switch as C
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1071_unseen_switch')
PLAN = ROOT/'protocol.json'
V,W,P,M = C.V,C.W,C.P,C.M


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(C.PLAN)['pins']
    files = [Path(__file__),Path(C.__file__),C.PLAN]
    for name in P.SCREEN:
        f = C.ROOT/f'{name}-hybrid-0.json.gz'
        z = _read(f)
        assert z['trial']['score']>=20 and z['censored']
        files.append(f)
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seed=P.CONFIRM_SEEDS[0],
        views=C.VIEWS,cap=2400,method='Unchanged TT1069 controller after the first '
        'TT1070 hybrid trials reached the time cap on all three development '
        'profiles. No TT1070 memory transfer. Reset to table tennis only '
        'for each profile and view. Two held-out physics settings, one '
        'matched fresh initial drop, direct control with online updates '
        'from the first observation. No dedicated bounce practice or '
        'physics information provided. TT1075 settings were specified '
        'by a separate evaluator and its bench values were visible during '
        'development, so these are unplayed profiles, not blind to the '
        'researchers. Never tune on this comparison. A command limit is '
        'a right-censored observation, never a drop.',
        gate='Seek >=30 consecutive bounces at first release under both '
        'physics settings with hybrid and report wrist independently. '
        'Report attainment of 100 separately. Verify commands, camera '
        'estimates and physical events. Controls at shorter horizons '
        'and replication on more seeds required for stronger claims.'))
    print(_hash(PLAN))


def path(profile,view):
    return ROOT/f'{profile}-{view}.json.gz'


def check(profile,view):
    p = _read(PLAN)
    assert profile in p['profiles'] and view in p['views']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def run(profile,view):
    p = check(profile,view)
    f = path(profile,view)
    assert not f.exists()
    w = V.WristWorld(view=view,physics=asdict(P.PROFILES[profile]))
    try:
        m = M.Oscillator(w.limits,W.CENTER,W.RISE)
        z = C.B.play(w,m,p['seed'],p['cap'])
        z.update(profile=profile,view=view,protocol=_hash(PLAN))
        _write(f,z)
        print(profile,view,w.score,w.ticks,w.reason,z['after'],flush=True)
    finally:
        w.close()


def report():
    p = _read(PLAN)
    rows = []
    for view in p['views']:
        for profile in p['profiles']:
            check(profile,view)
            f = path(profile,view)
            z = _read(f)
            r = z['trial']
            assert z['protocol']==_hash(PLAN) and r['seed']==p['seed']
            assert r['ticks']==len(r['actions'])==len(z['history'])
            assert r['score']==sum(v['kind']=='bounce' for v in r['events'])
            w = V.WristWorld(view=view,physics=asdict(P.PROFILES[profile]))
            try:
                m = M.Oscillator(w.limits,W.CENTER,W.RISE)
                assert z['before']==m.state()
                for (x,q,t),u in zip(z['history'],r['actions'],strict=True):
                    cmd = m.step(None if x is None else np.array(x),np.array(q),np.array(t))
                    assert np.array_equal(cmd,u)
                assert z['after']==m.state()
            finally:
                w.close()
            rows.append(dict(file=f.name,sha256=_hash(f),score=r['score'],end=r['reason'],
                             censored=z['censored'],ticks=r['ticks'],updates=z['after']['trials']))
            print(rows[-1])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
