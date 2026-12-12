"""Check targeted physical training against TT1275 and the independent tape replay."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1302_left_audit as audit, tt1303_left_windows as windows
from scripts.experimental import tt1304_left_replay as replay
from scripts.experimental.tt4_transfer_trial import _hash, _read

pilot = audit.pilot


def test_development_launches_and_awards():
    plan = _read(pilot.PLAN)
    assert plan['deck'] == _read(pilot.HISTORY)['deck']
    ids = plan['deck']['fingerprints']
    held = _read(pilot.base.L.PLAN)['deck']['fingerprints']
    assert set(ids).isdisjoint(held) and set(ids.values()).isdisjoint(held.values())
    evidence = _read(replay.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in evidence['pins'].items())
    assert len(evidence['points']) == pilot.N
    for p in evidence['points']:
        path = pilot.ROOT/f"prior-{p['index']:02}.json.gz"
        game = _read(path)
        pilot.S.check_game(game)
        pt = game['points'][p['point']]
        assert p['source'] == _hash(path)
        assert p['events'] == windows.replay.R.digest_json(pt['events'])
        assert p['placements'] == windows.replay.R.digest_json(pt['placements'])
        assert p['count']['reason'] == 'arm_fault'
        assert p['stats']['near'] == game['returns']


def test_every_earned_window_matches_original_public_readings():
    history = _read(audit.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in history['pins'].items())
    assert audit.summarize(history['arrivals']) == history['counts']
    cfg = _read(windows.PLAN)
    assert all(_hash(Path(f)) == h for f, h in cfg['pins'].items())
    model = windows.T.motor('prior')
    for a, (r, cut) in zip(history['arrivals'], windows.load(model), strict=True):
        assert (a['source'], a['point'], a['leg']) == (r['f'], r['j'], r['k'])
        pt = _read(Path(r['f']))['points'][r['j']]
        trial = audit.metric.approach(pt, r['f'], r['j'], r['k'])
        assert all(a[k] == v for k, v in trial.items())
        assert a['fast_deep_left'] == audit.qualifies(trial)
        ticks = pt['windows'][r['k']]['ticks']
        assert r['source'] == windows.replay.R.digest_json(ticks[:7])
        assert r['x'] == trial['cutoff'] and r['onset'] == ticks[0]['x']
        assert trial['paid'] == r['paid']
        np.testing.assert_array_equal(cut.args[1], ticks[6]['q'])
        np.testing.assert_array_equal(cut.args[2], ticks[5]['q'])
        np.testing.assert_array_equal(cut.args[3], ticks[6]['ref'])
