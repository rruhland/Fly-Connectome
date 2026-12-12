"""Revisit table tennis between fresh wrist-only drops under changing physics."""
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1752_alternating_revisit as R, tt2000_height_memory as M
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

V,A,J,B,H,D = R.V,R.A,R.J,R.B,R.H,R.D
T = M.T
ROOT = Path('artifacts/tt2060_wrist_switch')
PLAN = ROOT/'protocol.json'
PROFILES = dict(
    V=replace(M.PROFILES['R'],mass=1.17,gravity=.94,gain=.88,bearing_deg=73.,mean_mps=.57),
    W=replace(M.PROFILES['S'],mass=.88,gravity=1.09,gain=1.02,bearing_deg=231.,mean_mps=.59),
    X=replace(M.PROFILES['T'],damping=1.31,gravity=.93,drag=1.2,bearing_deg=114.,mean_mps=.49),
    Y=replace(M.PROFILES['U'],damping=.95,gravity=1.08,drag=.81,bearing_deg=263.,mean_mps=.65))
JOBS = list(zip(range(2060121201,2060121205),PROFILES,strict=True))
ROLES = ['carry','reset','static']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(M.PLAN)
    files = [Path(m.__file__) for m in (R,M,T,T.B,V,V.T,A,A.sensor,A.sensor.shared,A.X.U)]
    files += [Path(__file__),A.END,V.M.PLAN,V.ROOT/'summary.json',M.PLAN,T.MODEL]
    files.extend(R.pair(i) for i in range(4))
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,physics={k:asdict(v) for k,v in PROFILES.items()},
        jobs=JOBS,roles=ROLES,method='Start at the TT1290 hybrid table endpoint. '
        'No bounce history. Carry TT2000 wrist height updates across four new '
        'drops under four unannounced profiles. After each drop return to the '
        'hybrid table for one TT1296 historical game on the same mechanical '
        'assembly. Require exact game commands, events, images by digest, and '
        'table updates. Keep task memories separate. Compare drops on the same '
        'releases against restarting from the wrist table response each time, '
        'with and without within-drop height learning. All use tilt correction. '
        'Count consecutive verified flights through 270 commands.',
        gate='Exact revisits and no corruption of either memory. Seek ten '
        'flights on 3/4. Claim carry benefit only if at least one additional '
        'ten-flight run and lower first-rise error vs reset.'))


def create(w,venue,role):
    player = A.player(w,venue[3],'hybrid',_read(A.END)['end'],'carry')
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    assert T.B.survey(player.nominal)==T.B.survey(nominal)
    actor = M.player(nominal,w.limits,T.F.calibrate()['checkpoint'],
                     'static' if role=='static' else 'motor')
    player.bounce = actor.bounce
    begin,step = player.begin,player.step
    def switch(mode):
        if mode=='bounce':
            player.table.checkpoint()
            actor.begin(mode)
            player.mode = mode
        else:
            begin(mode)
    def command(frames,q,ref):
        return actor.step(frames,q,ref) if player.mode=='bounce' else step(frames,q,ref)
    player.begin,player.step = switch,command
    return player,actor


def run(role,slot):
    assert role in ROLES
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    deck = _read(V.M.PLAN)['deck']
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw),B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',PROFILES)):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        venue[0].max_steps = 1000000
        guard = J.audit.drops.audit_cad()
        for i,(seed,key) in enumerate(JOBS):
            w = D.make_world(key,view='wrist')
            try:
                A.X.U.configure(w,venue)
                if i==0 or role!='carry':
                    player,actor = create(w,venue,role)
                    limits = np.asarray(w.limits)
                np.testing.assert_array_equal(limits,w.limits)
                before = player.checkpoint()
                trial,rgb = A.drop(w,player,seed,270)
                proof = D.check_drop(trial,guard)
                changed = player.checkpoint()
                assert changed['table']==before['table']
            finally:
                w.close()
            game = None
            if role=='carry':
                with V.opponent(venue[0]):
                    game = V.game(venue,player,deck,i)
                assert digest_json(game)==_read(R.pair(i))['control']
            after = player.checkpoint()
            assert changed['bounce']==after['bounce']
            _write(ROOT/f'{key}-{role}.json.gz',dict(protocol=_hash(PLAN),role=role,
                trial=trial,rgb=rgb,proof=proof,history=actor.history,limits=limits.tolist(),
                before=before,changed=changed,after=after,game=game))
            print(key,role,trial['score'],trial['reason'],after['bounce'],flush=True)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
