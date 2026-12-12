"""Pair the moving wrist alone with wrist plus one fixed camera."""
from pathlib import Path
import sys
from dataclasses import asdict
from . import tt1069_oriented_return as M, tt1061_wrist_bounce as V, tt1068_first_switch as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1070_wrist_switch')
PLAN = ROOT/'protocol.json'
W,P = B.W,B.P
VIEWS = ('hybrid','wrist')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (M,V,B,W,P)]+[Path(__file__),B.PLAN,B.ROOT/'summary.json']
    pins = _read(B.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.SCREEN,seeds=P.SCREEN_SEEDS[3:6],cap=420,views=VIEWS,
        method='TT1068 exposed large reference changes during attempted '
        'simultaneous tilt and vertical tracking. TT1069 uses the learned '
        'angle to displacement coupling and TT653 response lag, with '
        'normal velocity learned from TT905. Only TT learning enters the '
        'initial state. This is a redesigned controller after inspecting '
        'the first pilot. Use fresh drops. Reset to TT experience for '
        'each hidden configuration. Carry memory across three matched '
        'releases per moving camera arrangement. Score zero-shot and '
        'subsequent adaptation separately. Censor at 420 commands.',
        gate='To proceed seek >=5 bounces on first drop and >=15 total '
        'on each of three physics conditions with the hybrid view. '
        'Compare the wrist alone under identical initial settings. '
        'If missed, isolate observation and command problems separately.'))
    print(_hash(PLAN))


def run(profile):
    p = _read(PLAN)
    assert profile in p['profiles']
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for view in VIEWS:
        w = V.WristWorld(view=view,physics=asdict(P.PROFILES[profile]))
        try:
            m = M.Oscillator(w.limits,W.CENTER,W.RISE)
            for i,seed in enumerate(p['seeds']):
                f = ROOT/f'{profile}-{view}-{i}.json.gz'
                z = B.play(w,m,seed,p['cap'])
                z.update(profile=profile,view=view,protocol=_hash(PLAN))
                if f.exists():
                    old = _read(f)
                    assert all(old[k]==z[k] for k in z if k!='cpu')
                else:
                    _write(f,z)
                print(profile,view,i,w.score,w.ticks,w.reason,z['after'],flush=True)
        finally:
            w.close()


def report():
    p = _read(PLAN)
    files,scores = {},{}
    for profile in p['profiles']:
        scores[profile] = {}
        for view in VIEWS:
            rows = []
            end = None
            for i,seed in enumerate(p['seeds']):
                f = ROOT/f'{profile}-{view}-{i}.json.gz'
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['trial']['seed']==seed
                assert end is None or z['before']==end
                end = z['after']
                rows.append([z['trial']['score'],z['censored']])
                files[f.name] = _hash(f)
            scores[profile][view] = rows
        print(profile,scores[profile])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,scores=scores))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
