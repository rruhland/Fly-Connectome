"""Do table motor timing and within-drop updates matter at 0.8 rebound?"""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2347_long_audit as H
from .tt4_transfer_trial import _hash,_read,_write

A,F,V,L = H.A,H.F,H.V,H.L
E = V.E
ROOT = Path('artifacts/tt2348_transfer_controls')
PLAN = ROOT/'protocol.json'
ROLES = ('zero','frozen')


def design():
    ROOT.mkdir()
    p = _read(L.PLAN)
    files = [Path(__file__),Path(H.__file__),L.PLAN,H.ROOT/'summary.json']
    files.extend(L.ROOT/f'{k}-assumed.json.gz' for _,k in F.JOBS)
    p['pins'].update(L.W.pins(files))
    _write(PLAN,dict(p,roles=ROLES,method='Follow-up controls selected after '
        'the 0.8 player survived all four long trials. Zero omits table '
        'encoder timing by setting oscillator lead to zero. Frozen retains '
        'table motor timing and freezes tilt, rebound and gravity updates. '
        'Both use the same TT2256 wrist scan and TT2342 slide from 0.8. '
        'Historical first drops only. No new assignments or retention claim.',
        gate='A component matters here if its removal loses at least two '
        'thirty-flight runs. Report every endpoint and first-rise MAE.'))


def actor(nominal,limits,role):
    m = F.actor(nominal,limits,'fixed' if role=='frozen' else 'assumed')
    b = m.bounce
    b.e = .8
    if role=='zero':
        step = b.step
        def no_lead(x,q,ref):
            if b.start is None:
                with patch.object(E.T.B.N.M,'lag',lambda *args:0.):
                    return step(x,q,ref)
            return step(x,q,ref)
        b.step = no_lead
    return m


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
                m = actor(nominal,w.limits,role)
                t,rgb = E.A.drop(w,m,seed,L.CAP)
                proof = E.D.check_drop(t,guard)
                rise = F.D.H.replay(w,t)
                _write(ROOT/f'{k}-{role}.json.gz',dict(role=role,protocol=_hash(PLAN),
                    trial=t,rgb=rgb,history=m.history,limits=np.asarray(w.limits).tolist(),
                    final=m.bounce.state(),delay=m.bounce.delay,proof=proof,rise=rise))
                print(k,role,F.B.count(t),t['score'],t['reason'],t['ticks'],flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
