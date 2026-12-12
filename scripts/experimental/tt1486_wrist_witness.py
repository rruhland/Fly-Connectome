"""Reissue TT1440 controls and reconstruct motor decisions from 30 Hz wrist RGB."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1485_wrist_transfer as study, tt1442_retained_review as optical
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1486_wrist_witness')
PUBLIC = ROOT/'evidence.json.gz'
panel, rig = study.panel, study.rig


def replay(env, fit, point):
    arena, _, _, _, nominal, (stride, low, high) = env
    sensor = panel.phase.L.WristOnly(nominal, panel.C.eye.Registration(_read(fit)))
    packets, stock, encoders, rgb = [], [], [], sha256()
    with panel.C.S.C.NEAR.local.partner.enabled([]):
        arena.launch(point['shot'], card=point['card'])
        arena.partner.reset(seed=point['card']['seed'])
        for t, action in enumerate(point['actions']):
            q = arena.joints.copy()
            encoders.append(q.tolist())
            frame = None
            if t % 2 == 0:
                frame = arena.render_wrist()
                rgb.update(frame.tobytes())
                packets.append(panel.history.capture.packet(sensor.at(q), frame))
            x = sensor.step(t, frame, q)
            stock.append(None if x is None else x.tolist())
            assert np.array_equal(np.r_[arena.ball, arena.velocity], point['trace'][t]['evaluation'])
            end, truncated, _ = panel.C.O.advance(arena, action)
            assert not truncated and (not end or t+1 == len(point['actions']))
        assert end or point['reason'] == 'cap'
        assert rgb.hexdigest() == point['rgb']
        assert panel.digest_json(arena.events) == panel.digest_json(point['events'])
        assert panel.digest_json(arena.point_placements()) == point['placements']
    return dict(encoders=encoders, packets=packets, stock=stock, rgb=rgb.hexdigest())


def reconstruct(player, record, point, limits):
    stride, low, high = map(np.asarray, limits)
    player.begin_point()
    ref = np.array(_read(panel.C.S.C.NEAR.source.PLAN)['ready'])
    awards = {e['step']:e['side'] for e in point['events'] if e['kind'] == 'legal_return'}
    updates = optical.replay(record['packets'], record['stock'])
    for t, (q, row, action, grade) in enumerate(zip(record['encoders'], updates, point['actions'],
                                                  point['trace'], strict=True)):
        observed = row['estimates']['retained']
        assert observed == grade['estimates']['retained']
        u = player.step(observed, np.asarray(q), ref)
        assert np.array_equal(u, action)
        ref = np.clip(ref + stride*u, low, high)
        if t+1 in awards:
            player.on_return(awards[t+1])
    if point['reason'] == 'arm_fault':
        player.on_arm_failure()


def run():
    ROOT.mkdir(exist_ok=True)
    study.checked()
    logs = []
    with rig.setup(2, 'common134') as (env, fit):
        hardware = rig.hardware(env[0])
        limits = [v.tolist() for v in env[5]]
        for i in range(study.N):
            path = study.path('retained', i)
            game = _read(path)
            assert game['protocol'] == _hash(study.PLAN)
            assert game['hardware'] == hardware
            player = study.pairs.trial.practice.Look(_read(study.pairs.trial.practice.FIT)['pose'])
            player.restore(_read(study.pairs.START))
            records = []
            for point in game['points']:
                record = replay(env, fit, point)
                reconstruct(player, record, point, limits)
                records.append(record)
            assert player.checkpoint() == game['end']
            logs.append(dict(index=i, source=_hash(path), points=records))
            _write(PUBLIC, dict(script=_hash(Path(__file__)), protocol=_hash(study.PLAN),
                                limits=limits, games=logs))
            print(i, rig.cpu(), flush=True)


if __name__ == '__main__':
    run()
