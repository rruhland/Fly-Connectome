import gzip
import json

import pytest

from scripts.continual import release_identity as identity, release_identity_score as audit


def event(t, down, side=0, *, lock=False, grant=False):
    # One pixel of displacement equals 1 mm with this held radius.
    return (t+.010, t, [50., 50.+down, 20.],
            dict(stamp=t, ball=[50., 50.+side, 20.]), [50., 50., 20., 50.] if lock else None, grant)


def test_first_mark_passes_second_exceeds_envelope():
    policy = identity.Release()
    assert policy.observe(*event(0, 0, lock=True)) is None
    assert policy.observe(*event(.032, 21.79, 18.44)) is None
    assert policy.side.violation is None
    result = policy.observe(*event(.064, 63.9, 54.19, grant=True))
    assert result['original'] == pytest.approx(.074)
    assert result['side'] is None and result['wrist'] is None and result['either'] is None
    assert policy.side.violation['limit'] == pytest.approx(.052392)
    assert policy.observe(*event(.096, 79, 71, grant=True)) == result


def test_bad_prefix_sticks_until_a_new_lock():
    policy = identity.Release()
    policy.observe(*event(0, 0, lock=True))
    policy.observe(*event(.032, 15, 14))
    policy.observe(*event(.064, 55, 40))
    result = policy.observe(*event(.096, 78, 77, grant=True))
    assert result['side'] is None and result['either'] is None and result['wrist'] == result['original']
    second = identity.Release()
    second.observe(*event(0, 0, lock=True))
    second.observe(*event(.032, 55, 50))
    second.observe(*event(.100, 0, lock=True))
    result = second.observe(*event(.140, 10, 9, grant=True))
    assert all(at == pytest.approx(.150) for at in result.values())


def test_no_duplicate_or_invented_marks():
    state = identity.Fall(0., [0., 0., 20.])
    state.observe(.032, None)
    assert state.rest == state.last == 0.
    state.observe(.064, [0., 20., 20.])
    state.observe(.064, [0., 100., 20.])
    assert state.checks == 1 and state.violation is None
    with pytest.raises(ValueError):
        state.observe(.02, [0., 0., 20.])
    with pytest.raises(ValueError):
        identity.Release().observe(0, 0, None, {'stamp': .001}, None, False)


def test_receipts_and_identical_views():
    d = audit.report()
    assert d == json.loads((audit.ROOT/'results.json').read_text())
    assert d['reference_stopped']
    assert d['summaries']['cl805']['original']['grants'] == 33
    raw = json.loads(gzip.decompress((audit.ROOT/'marks.json.gz').read_bytes()))
    for seed in range(81601, 81609):
        rows = {r['kind']: r for r in raw['fresh'] if r['seed'] == seed}
        drop, twin = rows['drop'], rows['swap0']
        assert drop['digests'] == twin['digests']
        assert identity.replay(drop['trace']) == identity.replay(twin['trace'])
        for kind in audit.SWITCH:
            assert all(x != y for x, y in zip(drop['digests'], rows[kind]['digests'], strict=True))
