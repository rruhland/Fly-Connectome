import pytest
from scripts.continual.identity_gap import Departure, ROOT, play


def test_remote_jump_and_long_loss_break_identity():
    d = Departure(0., (10.,20.,20.))
    d.update(.032,(10.,76.,20.))
    assert d.broken and d.began is None
    d.update(.064,(10.,25.,20.))
    assert d.broken
    gap = Departure(0., (10.,20.,20.))
    gap.update(.05,None)
    gap.update(.10,(10.,25.,20.))
    assert gap.broken


def test_clear_descent_requires_fresh_stamp_and_forward_time():
    d = Departure(0., (10.,20.,20.))
    d.update(0.,(10.,70.,20.))
    assert d.began is None and not d.broken
    d.update(.032,(10.,25.,20.))
    assert not d.broken and d.began==.032
    with pytest.raises(ValueError):
        d.update(.02,(10.,27.,20.))


def test_hidden_original_counterexample_preserved():
    for seed in (71816,71817):
        records = play.read(ROOT/f'case-{seed}.json.gz')
        assert len(records)==4
        for r in records:
            assert r['times']['allowed'] is not None and r['times']['verified'] is None
