import gzip
import json
import numpy as np
import pytest

from scripts.continual import chroma_flank as gate, chroma_flank_score as audit


def test_common_brightness_is_removed_only_from_flanks():
    im = np.full((120, 120, 3), 155., dtype=float)
    im[:52] = (108, 126, 154)
    patch = im + np.arange(120)[:, None, None]/2
    original = patch.copy()
    for side in (-1, 1):
        a = gate.Chroma(im, 60, 52, 14, side)
        b = gate.Chroma(patch, 60, 52, 14, side)
        assert a.valid and b.valid and a.origin == b.origin
        assert np.allclose(a.strip(im, 20, 70), b.strip(patch, 20, 70))
    assert np.array_equal(original, patch)


def test_a_gray_edge_can_lose_contrast():
    im = np.full((100, 100, 3), 180., dtype=float)
    im[:50] = 125
    old = gate.separation.Flank(im, 50, 50, 14, 1)
    new = gate.Chroma(im, 50, 50, 14, 1)
    assert old.valid and not new.valid
    assert new.locate(im, 1.5) is None


def test_gate_receipt_needs_both_edges_and_identity():
    event = dict(stamp=.1, read=.12, allowed=True, evidence=True, verified=True,
                 departure=1., clearance=.4, shifts=[0., None],
                 continuity=[dict(began=.05, broken=False), dict(began=.05, broken=False)])
    row = dict(kind='drop', deadline=.2, chroma=dict(at=.12, locks=1, candidates=[event]))
    with pytest.raises(AssertionError):
        audit.outcome(row, 'chroma')
    event['shifts'][1] = 0.
    event['continuity'][0]['broken'] = True
    with pytest.raises(AssertionError):
        audit.outcome(row, 'chroma')
    event['continuity'][0]['broken'] = False
    assert audit.outcome(row, 'chroma')['lead_ms'] == pytest.approx(80)


def test_replay_all_receipts():
    result = audit.report()
    assert json.loads((audit.ROOT/'results.json').read_text()) == result
    raw = json.loads(gzip.decompress((audit.ROOT/'receipts.json.gz').read_bytes()))
    for row in raw['archive']:
        at = row['original']['at']
        assert row['last'] == (59 if at is None else round(30*at))
    assert result['archive']['original']['releases']['absent'] == 7
    assert result['fresh']['original']['waits']['n'] == 48
    assert result['fresh']['chroma']['releases']['n'] == 16
    for cell in result['cells'].values():
        assert cell['chroma']['releases']['n'] == 4
        assert cell['original']['waits']['n'] == 12


def test_near_replacement_passed_original_continuity():
    all_rows = json.loads(gzip.decompress((audit.ROOT/'receipts.json.gz').read_bytes()))
    row, = [r for r in all_rows['fresh'] if r['seed'] == 81202 and r['kind'] == 'near'
            and r['gray'] and r['color']]
    assert audit.outcome(row, 'original')['false_start']
    assert audit.outcome(row, 'chroma')['reason'] == 'missing_flank'
    first = row['original']['candidates'][-1]
    assert first['read'] == pytest.approx(.1)
    assert first['shifts'] == [0., 0.]
    assert first['clearance'] == pytest.approx(1.52713248)
    assert not any(q['broken'] for q in first['continuity'])
