"""First-drop transfer of response inferred from gentle table feeds."""
from dataclasses import asdict
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

from . import tt1511_table_response as T, tt1295_coupled_shift as A
from .tt4_transfer_trial import _read, _write, _hash

J, B, H, D, W = A.J, A.B, A.H, A.D, A.W
ROOT = Path('artifacts/tt1530_feed_transfer')
PLAN = ROOT/'protocol.json'
TABLE = T.ROOT/'summary.json'
ARMS = ('feed', 'game')


def prior(histories):
    """Only optical points and joint observations from the table."""
    samples = [T.trial.estimate(h) for h in histories]
    assert len(samples) == 4 and all(samples)
    return median(s['response'] for s in samples)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    table = _read(TABLE)
    assert table['code'] == _hash(Path(T.__file__))
    files = [TABLE, A.PLAN, Path(__file__), Path(T.__file__), Path(T.trial.__file__),
             Path(A.__file__), Path(A.X.U.__file__), T.trial.C.MODEL, T.trial.C.A.MODEL,
             Path(T.trial.C.__file__), Path(A.X.K.__file__), Path(J.D.M.__file__)]
    responses, physics = {}, {}
    for k, (stiff, damp, friction) in T.SETTINGS.items():
        group = table['groups'][k]
        assert group['code'] == _hash(Path(T.trial.__file__))
        data = []
        for row in group['rows']:
            f = Path(row['source'])
            assert _hash(f) == row['sha256']
            files.append(f)
            data.append(_read(f)['history'])
        responses[k] = prior(data)
        assert responses[k] == table['response'][k]
        physics[k] = asdict(D.Dynamics(poll_steps=3, tau_ms=8., half_play_counts=1.25,
            bearing_deg=307., mean_mps=.34, gust_mps=.16, gust_hz=.74,
            gain=.95, strength=.94, armature=1.07, stiffness=stiff,
            damping=damp, friction=friction))
    game = _read(T.trial.C.MODEL)['restitution']
    assert game == _read(A.END)['end']['bounce']['e']
    pins = _read(A.PLAN)['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN, dict(pins=pins, feed=responses, game=game, physics=physics, cap=32,
        seeds=list(range(1530121201,1530121205)), target=W.RISE, arms=ARMS,
        method='Same four releases under each TT1511 contact response. '
        'Fresh coupled drive, air and actuator setting, no online adaptation. '
        'Both players use TT1290 body, corrected wrist and left RGB. '
        'Swap only the response from TT1066 for that from four TT1511 '
        'table feeds on the corresponding paddle. Stop at failure or 32 commands. '
        'CPU budget may shorten panel. Require all pairs with first contact '
        'awarded and at least 10% smaller mean absolute first-rise error '
        'on each setting to continue.'))


def drop(w, rig, seed, e, cap):
    player = A.player(w, rig, 'hybrid', _read(A.END)['end'], 'frozen')
    player.bounce.e = e
    before = player.checkpoint()
    packets = []
    step = player.bounce.step

    def record(x, q, ref):
        packets.append([None if x is None else x.tolist(), q.tolist(), ref.tolist()])
        return step(x, q, ref)

    with patch.object(player.bounce, 'step', record):
        tape, rgb = A.drop(w, player, seed, cap)
    assert player.checkpoint() == before
    return dict(trial=tape, state=before, history=packets,
                limits=[v.tolist() for v in w.limits], rgb=rgb)


def run(slot):
    start = time.process_time()
    plan = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in plan['pins'].items())
    settings = {k:D.Dynamics(**v) for k,v in plan['physics'].items()}
    with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
          B.env(int(slot)) as (venue, hardware), B.board.builder(B.SPEC),
          patch.object(D, 'PROFILES', settings)):
        assert hardware == _read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        longest = 0.
        for seed in plan['seeds']:
            for k in settings:
                then = time.process_time()
                if then-start+longest > 83:
                    return
                w = D.make_world(k, view='hybrid')
                try:
                    A.X.U.configure(w, venue)
                    for arm, e in zip(ARMS, (plan['feed'][k], plan['game']), strict=True):
                        z = drop(w, venue[3], seed, e, plan['cap'])
                        proof = D.check_drop(z['trial'], guard)
                        _write(ROOT/f'{seed}-{k}-{arm}.json.gz',
                               dict(z, protocol=_hash(PLAN), proof=proof))
                finally:
                    w.close()
                now = time.process_time()
                longest = max(longest, now-then)
                print(k, seed, round(now-start, 2), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
