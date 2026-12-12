"""Freeze the secondary TT1712 combination and test new contact and drive profiles."""
from dataclasses import asdict,replace
from pathlib import Path
from unittest.mock import patch
import sys
import time

from . import tt1713_downward_audit as C
from .tt4_transfer_trial import _hash,_read,_write

T = C.T
D, J, B, H, S = T.D, T.J, T.B, T.H, T.S
ROOT = Path('artifacts/tt1750_changed_contact')
PLAN = ROOT/'protocol.json'
ARMS = dict(original=('game',-.04),span_free=('span',-.38),
            game_free=('game',-.38),span_limited=('span',-.04))
CAP = dict(original=76,span_free=76,game_free=32,span_limited=32)
PROFILES = {
    'A':replace(T.M.DRIVE,mass=.935,stiffness=.905,damping=1.087,friction=1.125,
                gain=1.035,strength=.965,armature=.955,poll_steps=2,tau_ms=6.75,
                half_play_counts=.875),
    'B':replace(T.M.DRIVE,mass=1.075,stiffness=1.105,damping=.915,friction=.875,
                gain=.905,strength=.915,armature=1.135,poll_steps=4,tau_ms=11.25,
                half_play_counts=1.625),
}


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    assert T.priors()==p['priors']
    files = [T.PLAN,T.ROOT/'summary.json',Path(C.__file__),Path(__file__),Path(D.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(arms=ARMS,cap=CAP,physics={k:asdict(v) for k,v in PROFILES.items()},
             seeds=list(range(1750121201,1750121209)),profiles=['A','B']*4,
             method='Prospective TT1712 secondary comparison. No table refit, '
             'fixed original game or TT1711 contact-spanning prior. No bounce '
             'fit or adaptation. Hide the new ball, contact and drive settings '
             'from the player, preserve wind. Eight fresh matched releases. '
             'Primary span_free vs original on first absolute rise error, '
             'two controls change either prior or speed floor alone. Require '
             'all 32 first contacts awarded, 6/8 strict wins, 20% lower mean '
             'and lower mean on each profile. Secondary early repetition check '
             'on the same primary arms, three consecutive credited contacts '
             'per drop and compare mean absolute error on flights 2 and 3. '
             'Call a repeat benefit only if both arms attain all three on '
             'every release and pooled later error improves by 20%.')
    _write(PLAN,p)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert p['physics']=={k:asdict(v) for k,v in PROFILES.items()}
    assert p['arms']=={k:list(v) for k,v in ARMS.items()} and p['cap']==CAP
    assert p['priors']==T.priors()
    return p


def run(slot):
    p = check()
    start = time.process_time()
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw),B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',PROFILES)):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        worlds = {}
        try:
            for seed,key in zip(p['seeds'],p['profiles'],strict=True):
                if key not in worlds:
                    worlds[key] = D.make_world(key,view='hybrid')
                    S.A.X.U.configure(worlds[key],venue)
                w = worlds[key]
                for arm,(kind,lower) in ARMS.items():
                    with patch.object(T.K,'Fixed',T.Measured),patch.object(T.Measured,'lower',lower):
                        z = S.drop(w,venue[3],seed,p['priors'][kind],CAP[arm])
                    proof = D.check_drop(z['trial'],guard)
                    _write(ROOT/f'{seed}-{arm}.json.gz',
                           dict(z,proof=proof,protocol=_hash(PLAN),arm=arm,profile=key))
                print(seed,key,round(time.process_time()-start,1),flush=True)
        finally:
            for w in worlds.values():
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
