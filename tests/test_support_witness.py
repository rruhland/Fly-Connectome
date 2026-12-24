import json

import numpy as np
import pytest

from scripts.continual import support_witness as actor, support_witness_score as study


def test_both_original_flanks_and_empty_center_required():
    background = np.full((90, 90, 3), 80, dtype=np.uint8)
    current = background.copy()
    current[16:42, 18:28] = 180
    current[16:42, 62:72] = 180
    held = current.copy()
    held[42:58, 37:53] = 180
    lock = (45, 50, 20)
    p = actor.inspect(background, held, current, lock)
    assert set(actor.permissions(.1, p, p).values()) == {.1}
    for image, good in [(held, 'flanks'), (background, 'center')]:
        x = actor.inspect(background, held, image, lock)
        grant = actor.permissions(.1, x, p)
        assert grant[good] == .1 and grant['both'] is None and grant['stale'] == .1
    assert all(v is None for v in actor.permissions(None, p, p).values())


def test_ties_contrast_and_clipping_abstain():
    black = np.zeros((80, 80, 3), dtype=np.uint8)
    for x, held, current in [(40, 50, 25), (40, 5, 5), (12, 50, 50)]:
        evidence = actor.inspect(black, black+held, black+current, (x, 40, 16))
        assert actor.permissions(.1, evidence, evidence)['flanks'] is None
    with pytest.raises(ValueError):
        actor.inspect(black, black, black[:2], (40, 40, 16))


def test_all_frames_available_in_same_read_compared():
    frames = [(1, .06, .1, 'a'), (0, .08, .1, 'b'), (0, .09, .1, 'c'), (1, .12, .14, 'd')]
    other = frames[:2]+[(0, .09, .1, 'x'), (1, .12, .14, 'y')]
    a = dict(empty='e', frames=frames, base=.1)
    b = dict(empty='e', frames=other)
    v = study.compare(a, b)
    assert not v['identical_at_grant'] and v['margin_ms'] == 0.


def test_receipts_match():
    out = study.report()
    assert out == json.loads((study.ROOT/'results.json').read_text())
    assert out['by_kind']['hidden']['base']['false'] == 2
    assert out['scores']['base']['n'] == 128
    assert out['scores']['both']['accepted'] == 24
    assert out['scores']['both']['false'] == 35
    assert out['scores']['both']['unchanged_video'] == 9
    diagnostic = out['diagnostic']['groups']
    assert diagnostic['hidden']['identical'] == 0
    assert diagnostic['coast']['identical'] == 2
    assert diagnostic['show140']['identical'] == 6
    for k in ('coast', 'show140'):
        assert diagnostic[k]['too_late'] == 6
        for case in diagnostic[k]['cases']:
            if case['real'] is not None and case['real'] < case['deadline']:
                assert case['identical_at_grant']
