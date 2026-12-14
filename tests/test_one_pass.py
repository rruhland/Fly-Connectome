import json
import numpy as np

from scripts.continual import one_pass as study


def test_pinned_archive_and_block_limits():
    report = study.report()
    assert report == json.loads((study.ROOT/'results.json').read_text())
    assert not report['advance']
    assert sum(b['any'] for b in report['coverage'].values()) == 18
    assert sum(b['stable'] for b in report['coverage'].values()) == 4
    for run in report['studies'].values():
        rows = run['results']
        assert rows['primary']['paired'] == 4
        assert rows['carry']['controls']['frozen']['net'] == 1
        assert all(len(v['actions']) == 63 for v in rows.values())


def test_unused_awards_and_shift_labels_cannot_affect_choices():
    blocks, known, _ = study.load()
    actions, _ = study.replay(blocks, known, 'ADB', 'carry')
    pos = 0
    for key in 'ADB':
        b = blocks[key]
        n = len(b.x)
        mask = np.ones_like(b.y)
        mask[np.arange(n), actions[pos:pos+n]] = False
        b.y[mask] ^= True
        b.stable[:] ^= True
        pos += n
    blocks['practice'].y[~known] ^= True
    assert study.replay(blocks, known, 'ADB', 'carry')[0] == actions


def test_early_decisions_exclude_future_outcomes_and_cold_ignores_prior_rewards():
    blocks, known, _ = study.load()
    cold = study.replay(blocks, known, 'BDA', 'cold')
    blocks['practice'].y[:] ^= True
    assert study.replay(blocks, known, 'BDA', 'cold') == cold
    first = study.replay(blocks, known, 'BDA', 'carry')[0]
    blocks['D'].y[:] ^= True
    blocks['A'].y[:] ^= True
    changed = study.replay(blocks, known, 'BDA', 'carry')[0]
    assert first[:11] == changed[:11]


def test_single_feedback_signs_and_reset():
    blocks, known, _ = study.load()
    prior = blocks['practice']
    # 0 and 30 are bases. Only the other four corrections have a source lesson.
    assert list(zip(*np.where(~known))) == [(6, 1), (7, 3), (10, 5), (13, 2)]
    for role, delta in [('frozen', 0), ('carry', 2), ('wins', 1), ('faults', 1)]:
        memory = study.Memory(prior, known, role)
        assert len(memory.samples) == 14*6-4
        for bit in (True, False):
            memory.observe(prior.x[0], 0, bit)
        assert len(memory.samples) == 14*6-4+delta
    a = study.replay(blocks, known, 'ADB', 'reset')[0]
    b = study.replay(blocks, known, 'BDA', 'reset')[0]
    assert a == b[-10:]+b[10:53]+b[:10]
