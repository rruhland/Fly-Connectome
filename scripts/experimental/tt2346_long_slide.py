"""Extend both tied first-drop learners without resetting at 270 ticks."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2345_fresh_audit as V
from .tt4_transfer_trial import _hash,_read,_write

A,E,F,W = V.A,V.E,V.F,V.W
ROOT = Path('artifacts/tt2346_long_slide')
PLAN = ROOT/'protocol.json'
ROLES = ('slide','assumed')
CAP = 720


def design():
    ROOT.mkdir()
    p = _read(F.PLAN)
    files = [Path(__file__),Path(V.__file__),F.PLAN,V.ROOT/'summary.json',V.RISES]
    files.extend(V.path(k,r) for _,k in F.JOBS for r in ROLES)
    p['pins'].update(W.pins(files))
    _write(PLAN,dict(p,roles=ROLES,cap=CAP,method='Longer observation of TT2344, '
        'all eight previously censored slide and assumed trials. Reissue '
        'archived public commands and native physics for 270 ticks before '
        'resuming live wrist rendering. No reset of learner or body at cutoff. '
        'Independent native witness covers the entire trial. Report all '
        'uninterrupted counts, lost awards and physical endings.',
        gate='Seek 30 consecutive flights on three of four. Credit either '
        'rebound prior only for more runs at 30 and no fewer at the cutoff. '
        'Historical extension of short trials. No additional fresh drops.'))


def resume(w,actor,d):
    t = d['trial']
    assert t['ticks']==270 and t['reason'] is None
    w.reset(t['seed'])
    actor.begin('bounce')
    for row,u in zip(d['history'],t['actions'],strict=True):
        assert row[1]==w.arena.joints.tolist() and row[2]==w.arena.data.ctrl[w._axes].tolist()
        cmd = A.command(actor,row)
        assert cmd==u and actor.history[-1]==row
        done = w.step(cmd)
        assert not done
    out = w.record()
    assert all(out[k]==t[k] for k in t.keys()-{'observed','rgb_sha256'})
    assert actor.bounce.state()==d['changed']['bounce']
    rgb = sha256()
    for _ in range(270,CAP):
        frames = w.rgb()
        rgb.update(frames['wrist'].tobytes())
        u = actor.step(frames,w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy())
        if w.step(u):
            break
    return w.record(),rgb.hexdigest()


def run(slot):
    i = int(slot)
    seed,k = F.JOBS[i]
    A.check(_read(PLAN))
    nominal,_ = A.cameras()
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(i) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',F.PROFILES)):
        assert hw==_read(E.H.pilot.ROOT/'summary.json')['hardware']
        guard = E.J.audit.drops.audit_cad()
        w = E.D.make_world(k,view='wrist')
        try:
            E.A.X.U.configure(w,venue)
            for role in ROLES:
                d = _read(V.path(k,role))
                assert d['limits']==np.asarray(w.limits).tolist() and d['trial']['seed']==seed
                a = F.actor(nominal,w.limits,role)
                t,rgb = resume(w,a,d)
                proof = E.D.check_drop(t,guard)
                _write(ROOT/f'{k}-{role}.json.gz',dict(role=role,protocol=_hash(PLAN),
                    trial=t,suffix_rgb=rgb,history=a.history[270:],final=a.bounce.state(),proof=proof))
                print(k,role,F.B.count(t),t['score'],t['reason'],t['ticks'],flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
