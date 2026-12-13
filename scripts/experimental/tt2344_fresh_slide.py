"""Four new wrist releases, five matched policies and hybrid table revisits."""
from dataclasses import asdict,replace
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2343_slide_audit as B
from .tt4_transfer_trial import _hash,_read,_write

A,S,W,D = B.A,B.S,B.W,B.D
E = A.E
ROOT = Path('artifacts/tt2344_fresh_slide')
PLAN = ROOT/'protocol.json'
PROFILES = dict(
    AI=replace(D.PROFILES['AF'],gravity=.89,mass=1.08,friction=1.14,gain=.92,bearing_deg=263.,mean_mps=.69),
    AJ=replace(D.PROFILES['AH'],gravity=1.12,mass=.87,stiffness=.92,gain=1.04,bearing_deg=307.,mean_mps=.63),
    AK=replace(D.PROFILES['AD'],gravity=.91,mass=1.13,drag=1.17,damping=1.08,bearing_deg=81.,mean_mps=.64),
    AL=replace(D.PROFILES['AA'],gravity=1.09,mass=.89,drag=.94,gain=.98,bearing_deg=188.,mean_mps=.62))
JOBS = list(zip(range(2344121301,2344121305),PROFILES,strict=True))
ROLES = ['slide','plain','fixed','assumed','cold']


def design():
    ROOT.mkdir()
    p = _read(S.PLAN)
    files = [Path(__file__),Path(B.__file__),S.PLAN,B.ROOT/'summary.json']
    files.extend(E.R.pair(i) for i in range(4))
    p['pins'].update(W.pins(files))
    _write(PLAN,dict(p,jobs=JOBS,roles=ROLES,physics={k:asdict(v) for k,v in PROFILES.items()},
        method='Each release starts without bounce experience. Same TT2256 wrist '
        'calibration, TT1970 motor, 270 commands and public feedback. Slide uses '
        'TT2342, plain omits only the slide. Fixed retains slide but freezes '
        'tilt bias, rebound and gravity learning. Assumed and cold use slide '
        'with online updates from 0.8 and 0.5 rebound. Revisit one historical '
        'TT1296 hybrid table game per slide drop from its original table checkpoint.',
        gate='Seek at least three ten-flight runs with exact revisits. Credit '
        'slide, adaptation or rebound transfer separately only if more tens, '
        'no losses of previous tens and at least as many at cutoff as the '
        'respective comparator. For rebound also require lower first-rise MAE '
        'vs both assumed and cold. Score consecutive verified from first contact.'))


def actor(nominal,limits,name):
    m = W.player(nominal,limits,None,'motor')
    b = m.bounce
    if name=='fixed':
        b.step = super(E.T.B.L.Drift,b).step
    if name in ('assumed','cold'):
        b.e = .8 if name=='assumed' else .5
    if name!='plain':
        S.install(b)
    return m


def initial(i):
    state = _read(E.A.END)['end']
    if i:
        state['table'] = _read(E.R.pair(i-1))['game']['table']
    return state


def run(slot):
    i = int(slot)
    seed,k = JOBS[i]
    A.check(_read(PLAN))
    deck = _read(E.V.M.PLAN)['deck']
    original = E.A.player
    def restore(w,rig,view,state,arm):
        return original(w,rig,view,initial(i),arm)
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(i) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',PROFILES),patch.object(E.A,'player',restore)):
        assert hw==_read(E.H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        guard = E.J.audit.drops.audit_cad()
        w = E.D.make_world(k,view='wrist')
        try:
            E.A.X.U.configure(w,venue)
            for role in ROLES:
                path = ROOT/f'{k}-{role}.json.gz'
                if path.exists():
                    assert _read(path)['protocol']==_hash(PLAN)
                    continue
                with patch.object(D.C.M,'player',lambda n,l,cam,r:actor(n,l,role)):
                    m,a = E.create(w,venue,role)
                before = m.checkpoint()
                t,rgb = E.A.drop(w,m,seed,270)
                proof = E.D.check_drop(t,guard)
                changed = m.checkpoint()
                assert before['table']==changed['table']
                game = None
                if role=='slide':
                    with E.V.opponent(venue[0]):
                        game = E.V.game(venue,m,deck,i)
                    assert E.digest_json(game)==_read(E.R.pair(i))['control']
                assert changed['bounce']==m.checkpoint()['bounce']
                _write(path,dict(role=role,protocol=_hash(PLAN),before=before,changed=changed,
                    after=m.checkpoint(),game=game,trial=t,rgb=rgb,history=a.history,
                    limits=np.asarray(w.limits).tolist(),proof=proof))
                print(k,role,B.count(t),t['reason'],flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
