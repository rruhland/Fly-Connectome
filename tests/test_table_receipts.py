import json
from pathlib import Path
from hashlib import sha256

import numpy as np

from scripts.continual import body_recheck, table_receipts as timing, table_rhythm_score as compare


def test_slot_order_directly_from_applied_references():
    games = compare.audit.load(timing.table.DONOR, set())['games']
    changed = 0
    for g in games:
        for p in g['points']:
            slots = timing.current(p)
            applied = np.rad2deg(np.diff([a[3][1:4] for a in p['obs']], axis=0))
            np.testing.assert_allclose(slots, applied[:2*len(slots)].reshape(-1, 2, 3).transpose(0, 2, 1),
                                       atol=1.e-11, rtol=0.)
            old = timing.table.point_rows(p).x[:, :, :2].sum(2)
            changed += (abs(slots.sum(2)-old)>1.e-10).any(axis=1).sum()
    audit = compare.audit.load(timing.ROOT/'audit.json', set())
    assert changed == audit['changed'] == 1784
    assert timing.train() == json.loads(timing.PRIOR.read_text())


def test_timing_score_and_controls():
    d = compare.audit.load(timing.ROOT/'results.json', set())
    for k in ('table', 'short'):
        assert d['checks'][k] == compare.compare(d['scores'][k], d['scores']['cold'], d['effects'][k], d['waits'][k])
        assert d['scores'][k]['all_active'] == 18 and not d['checks'][k]['retained']
        assert len(d['changed'][k]) == 10


def test_retrained_body_prior_and_original_cold_control():
    assert body_recheck.train() == json.loads(body_recheck.STATE.read_text())
    d = json.loads((body_recheck.ROOT/'results.json').read_text())
    old = json.loads((body_recheck.original.room.ROOT/'results.json').read_text())
    assert d['scores']['cold'] == old['scores']['cold']
    assert all(sha256(Path(p).read_bytes()).hexdigest() == v for p, v in d['hashes'].items())
    decision = body_recheck.score.decide(*(d[k] for k in ('scores', 'effects', 'motion', 'settle')))
    assert decision['checks'] == d['checks'] and decision['advance'] == d['advance']
