from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt1047_early_posture as early
from scripts.experimental import tt1048_preparation_transfer as transfer


def test_bank_excludes_the_entire_held_launch(tmp_path, monkeypatch):
    rng = np.random.default_rng(1047)
    rows = rng.normal(0., .05, size=(80, 7, 31))
    rows[:, 0, :6] += [0., -.54, 1., .5, -4., 1.]
    rows[64:, 0, :6] = np.nan
    f = tmp_path/'bank.npz'
    np.savez(f, rows=rows, n=np.full(80, 7), launch=np.repeat([21, 22], [64, 16]))
    monkeypatch.setattr(early.P.F, 'TRAIN', f)
    bank = early.Bank({22})
    assert len(bank.keys) == 64
    result = bank.predict(rows[0, 0, :6], rows[0, 0, 6:21])
    assert result.shape == (15,) and np.isfinite(result).all()


def test_preparation_changes_only_the_first_six_controls():
    rng = np.random.default_rng(1047)
    drive = rng.normal(size=(38, 5))
    edits = rng.normal(size=(3, 6, 5))
    result = early.apply(drive, edits)
    np.testing.assert_array_equal(result[0], drive[:32])
    for i, delta in enumerate(edits, 1):
        np.testing.assert_array_equal(result[i, :6], drive[:6]+delta)
        np.testing.assert_array_equal(result[i, 6:], drive[6:32])


def test_only_onset_packet_and_previous_encoder_enter_readout():
    rng = np.random.default_rng(1048)
    agent = SimpleNamespace(offers=lambda *args: np.stack(args))
    history = rng.normal(size=(8, 18))
    expected = transfer.offers(agent, history)
    history[2:] = np.nan
    history[0, :6] = history[0, 12:] = np.nan
    np.testing.assert_array_equal(transfer.offers(agent, history), expected)


def test_transfer_counts_only_unchanged_award_agreements():
    paid = [True, False, True, False, True]
    y = [[1, 0, 1, 1], [0, 1, 1, 1], [0, 0, 0, 1], [0, 1, 0, 0], [1, 1, 0, 0]]
    rows = [dict(paid=v, trigger=i < 3, unusual=i > 2, opening=i == 0, awards=r)
            for i, (v, r) in enumerate(zip(paid, y, strict=True))]
    s = transfer.report(rows)
    assert s['disagree'] == [2]
    assert s['trigger']['saved'] == [0, 1, 1, 1]
    assert s['trigger']['lost'] == [0, 1, 0, 0]
    assert s['all']['legal'] == [2, 3, 2, 2]
    assert not s['advance']


def test_live_witnesses_have_exact_tapes_and_the_registered_edit():
    from scripts.experimental import tt1049_live_preparation as live
    from scripts.experimental.tt4_transfer_trial import _read, _hash
    from scripts.experimental.tt19_view_full_game import digest_json

    summary = _read(live.ROOT/'summary.json')
    assert summary['protocol'] == _hash(live.PLAN)
    assert {v['row'] for v in summary['rows']} == {66, 78, 90, 125}
    for v in summary['rows']:
        path = live.ROOT/f"case-{v['row']:03}.json.gz"
        assert v['digest'] == _hash(path)
        d = _read(path)
        assert d['verified']['commands'] == digest_json(d['tape'])
        assert len(d['tape']) == d['verified']['ticks']
        assert d['verified']['legal'] == v['live']
        assert np.max(np.abs(d['delta'])) <= .60000001
        assert np.max(np.abs(np.array(d['tape'])[:, 5])) < 1e-12
        pt = _read(live.Path(v['file']))['points'][v['j']]
        start = pt['windows'][v['k']]['t']
        expected = np.clip(np.add(pt['actions'][start][:5], d['delta'][0]), -.8, .8)
        np.testing.assert_array_equal(expected, d['tape'][0][:5])


def test_inner_rate_limit_precedes_live_intervention():
    from scripts.experimental import tt1049_saturation as audit
    args = (np.array([.8]), np.array([.07]), np.array([-.3]))
    np.testing.assert_allclose(audit.command(*args, inner=False), [.57])
    np.testing.assert_allclose(audit.command(*args, inner=True), [.50])
