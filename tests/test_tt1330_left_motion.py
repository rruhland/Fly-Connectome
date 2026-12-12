from pathlib import Path

import numpy as np

from scripts.experimental import tt1331_native_motion as live, tt1332_left_stability as stability
from scripts.experimental.tt4_transfer_trial import _hash, _read

motion = live.motion


def test_launch_split_and_feedback_selection():
    motion.check()
    cfg = _read(motion.PLAN)
    model = _read(motion.MODEL)
    assert model['protocol'] == _hash(motion.PLAN)
    assert model['history'] == _hash(motion.HISTORY)
    rounds = _read(motion.HISTORY)
    assert len(rounds) == motion.ROUNDS
    for item in rounds:
        assert np.argmin(item['cost']) == item['best']
        assert len(item['legal']) == motion.TRAIN
    r = rounds[-1]
    assert model['params']['weights'] == r['matrices'][r['best']]
    report = _read(motion.ROOT/'summary.json')
    assert report['model'] == _hash(motion.MODEL)
    train = report['records']['train']
    assert cfg['train'] == [r['launch'] for r in train]
    assert [x['legal'][1] for x in train] == [s[r['best']] for s in r['legal']]
    held = report['records']['held'] + report['records']['transfer']
    assert set(cfg['train']).isdisjoint(r['launch'] for r in held)
    for group, rows in report['records'].items():
        assert report['stats'][group] == motion.stats(rows)
        for row in rows:
            if not row['active']:
                assert row['legal'][:5] == [row['legal'][0]] * 5
    assert motion.cue(None) is None
    assert not motion.eligible(None, None)
    assert not motion.eligible([0., 0., 0., 0., -5.], [7., -.3, 1., 0., -4., .19])


def test_public_reconstruction_and_issued_tapes():
    for stage in (live, stability):
        assert all(_hash(Path(f)) == h for f, h in _read(stage.PLAN)['pins'].items())
        assert _read(stage.ROOT/'summary.json')['protocol'] == _hash(stage.PLAN)
    params = _read(motion.MODEL)['params']
    recorded = _read(live.ROOT/'summary.json')['rows']
    sensitivity = _read(stability.ROOT/'summary.json')['rows']
    m = live.T.motor('prior')
    assert len(recorded) == 25
    for (r, result), v, stat in zip(live.cases(), recorded, sensitivity, strict=True):
        assert v['movement'] == result['legal'][-1] == stat['legal'][0]
        assert v['prior'] == r['paid']
        assert v['launch'] == stat['launch'] == r['launch']
        path = live.ROOT/f"case-{v['i']:02}.json.gz"
        assert _hash(path) == v['digest']
        z = _read(path)
        assert z['protocol'] == _hash(live.PLAN)
        assert z['reissued']['commands'] == live.R.digest_json(z['tape'])
        assert len(z['tape']) == z['reissued']['ticks']
        assert z['sight'] == r['x'] and z['prev'] == r['prev']
        sight = motion.cue(z['sight'])
        assert motion.eligible(r['onset'], sight) == v['active']
        drives = motion.readout(params, sight)
        perturb = stability.probes(params, sight)
        np.testing.assert_array_equal(drives, perturb[0])
        np.testing.assert_allclose(perturb[1:5]-drives, drives-perturb[5:9], atol=1.e-12)
        assert stat['motor'] == sum(stat['legal'][1:9])
        assert stat['optical'] == sum(stat['legal'][9:])
        prev = np.array(z['prev'])
        for j, packet in enumerate(z['packets']):
            q = np.array(packet['q'])
            u = m.actor.act('optical', drives[j], q, prev, np.array(packet['ref']), m.limits)
            assert np.max(abs(u)) <= .8 and u[5] == 0.
            np.testing.assert_array_equal(u, z['tape'][j])
            prev = q
        assert not np.any(z['tape'][len(z['packets']):])
