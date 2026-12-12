"""Verify why TT951 formerly disagreed with the native controls and table contacts."""
from pathlib import Path

import numpy as np

from scripts.experimental import tt1105_replay_physics as replay
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_table_continuity_uses_only_completed_events():
    events = [dict(kind='bounce', step=3, side=-1),
              dict(kind='bounce', step=7, side=1),
              dict(kind='legal_return', step=7, side=-1),
              dict(kind='separation', step=8, collider='table')]
    assert not replay.table_contact(events, 6)
    assert replay.table_contact(events, 7)
    assert not replay.table_contact(events, 8)
    assert replay.table_contact(events[:-1], 7)
    assert not replay.table_contact(events+[dict(kind='bounce', step=9, side=1),
                                           dict(kind='separation', step=9, collider='table')], 9)


def test_scoped_compilation_preserves_earlier_evaluator(monkeypatch):
    old = replay.C.compiled
    fake = object()
    monkeypatch.setattr(replay, 'compiled', lambda _: fake)
    with replay.referee(True):
        assert replay.C.compiled() is fake
    assert replay.C.compiled is old


def test_archived_physical_velocity_and_precontact_angles():
    report = _read(replay.ROOT/'summary.json')
    filename = replay.ROOT/'rows.json.gz'
    assert report['protocol'] == _hash(replay.PLAN)
    assert report['rows'] == _hash(filename)
    rows = [r for data in _read(filename).values() for r in data]
    assert len(rows) == 362 and len({(r['launch'], r['leg']) for r in rows}) == 264
    assert all(r['native'] == r['revised']['legal'] for r in rows)
    wrong = [r for r in rows if r['native'] != r['old']['legal']]
    assert len(wrong) == 5 and all(r['contact'] for r in wrong)
    assert sum(bool((r['old']['joint'] or 0.) > 1e-7) for r in rows) == 142
    assert all(r['revised']['joint'] < 1e-7 if r['revised']['joint'] is not None
               else not r['native'] and not r['separated'] for r in rows)
    exits = [r for r in rows if r['separated']]
    assert len(exits) == 338
    assert all(r['revised']['velocity'] < 1e-7 for r in exits)
    assert sum(r['rate']['velocity'] is None for r in exits) == 11


def test_witness_at_the_lower_joint_limit():
    r = next(row for row in _read(replay.J.ROOT/'limits.json')['witnesses'] if row['i'] == 90)
    assert r['old']['legal'] and not r['actual'] and not r['new']['legal']
    assert r['old']['error'] > .007 and r['new']['error'] < 1e-10
    episode = _read(Path('artifacts/tt1049_live_preparation/case-090.json.gz'))
    issued = episode['tape'][10][1]
    before, after = [obs['ref'][1] for obs in episode['history'][10:12]]
    assert issued == -.8
    # Both methods end at the same reference. The trajectory differs inside
    # the control interval because the actual rate reaches the limit early.
    with np.load(replay.P.OBS) as f:
        step = f['stride'][1]/8
    native = max(after, before+step*issued)
    interpolated = before+(after-before)/8
    assert abs(native-interpolated) > .005
    assert max(after, before+step*issued*8) == after


def test_physics_variants_are_scoped_and_pinned():
    from scripts.experimental import tt1106_causal_preparation as causal
    for mod in (replay, causal):
        assert _read(mod.ROOT/'summary.json')['protocol'] == _hash(mod.PLAN)
        pins = _read(mod.PLAN)['pins']
        assert all(_hash(Path(f)) == h for f, h in pins.items())
    for f in ('rates.json', 'finish.json', 'limits.json'):
        pins = _read(replay.J.ROOT/f)['pins']
        assert all(_hash(Path(name)) == h for name, h in pins.items())


def test_live_preparation_recovers_after_recomputing_finish():
    from scripts.experimental import tt1106_causal_preparation as causal
    report = _read(causal.ROOT/'summary.json')
    rows = report['rows']
    checks = report['checks']
    witnesses = _read(causal.L.ROOT/'summary.json')['rows']
    assert [r['i'] for r in checks] == [r['row'] for r in witnesses]
    assert [r['refreshed'] for r in checks] == [r['live'] for r in witnesses]
    assert [r['i'] for r in checks if r['fixed'] != r['live']] == [78]
    assert all(r['error'] < 1e-7 for r in checks)
    assert report['verified'] and not report['gate']
    for g, data in rows.items():
        assert all(r['fixed'][0] == r['refreshed'][0] for r in data)
        for label in ('fixed', 'refreshed'):
            assert report['stats'][g][label] == causal.summary(data, label)
    assert report['stats']['transfer']['refreshed']['wins'] == [30, 29, 31, 33]


def test_generated_substep_and_contact_code_is_confined_to_replay(monkeypatch):
    """Exercise code generation without compiling a library or starting a worker."""
    from types import SimpleNamespace
    f = replay.C.L.F
    original = (f.FEEDBACK, f.INITIAL, f.inject, replay.C.B.inject)
    source = lambda: f.inject(f.CPP.read_text())
    monkeypatch.setattr(f, 'compiled', SimpleNamespace(__wrapped__=source))
    old = replay.C.compiled.__wrapped__()
    revised = replay.compiled.__wrapped__(True)
    assert 'double issued[6]' not in old and 'bool table_contact = false' in old
    assert 'issued[j] = std::clamp(u,-.8,.8)' in revised
    assert '(t < 32 && j < 5) ? issued[j]' in revised
    assert 'bool table_contact = received' in revised
    assert (f.FEEDBACK, f.INITIAL, f.inject, replay.C.B.inject) == original
    assert replay.C.compiled.__wrapped__() == old
