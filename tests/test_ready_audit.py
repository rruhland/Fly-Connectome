import json
import pytest
from scripts.continual import ready_audit as audit


def trial(stop=53):
    origin = [0, .8, .8, .8, 0]
    trace = []
    for i in range(-15, 60):
        target = list(origin)
        if i >= 14:
            target[1] += 5*audit.TICK
        q = list(origin)
        if i in (stop, stop+1):
            q[1] -= .36
        trace.append(dict(i=i, measured=q, issued=target, started=i >= 12,
                          stopped=i >= stop, readout={'h': 3} if i == 18 else None))
    return dict(seed=1, offer=1, prefix=dict(origin=origin), trace=trace, contacts=[], end='edge')


def test_five_reads_strict_and_relative():
    assert not audit.ready([[0]]*4)
    assert not audit.ready([[.35]]+[[0]]*4)
    assert audit.ready([[.35]]+[[0]]*5)
    d = audit.measure(trial())
    assert d['ready'] and d['at200'] and d['enough'] and not d['original']
    assert not d['held_ready'] and d['axes'] == ['shoulder']
    assert d['idle_reads'] == 34
    assert d['after_path'] == pytest.approx(.36)
    assert d['toward'] == pytest.approx(.36)
    assert d['local_steps'] == 3
    assert audit.return_steps([0, -34*audit.TICK, 4*audit.TICK]) == 17


def test_short_follow_up_never_fills_with_fictitious_readings():
    d = audit.measure(trial(54))
    assert d['follow'] == 5 and d['at200'] is None and not d['ready']
    d = audit.measure(trial(60))
    assert not d['expired'] and 'held_ready' not in d
    sample = trial()
    sample['trace'][-1]['issued'][2] += audit.TICK
    with pytest.raises(AssertionError):
        audit.measure(sample)


def test_material_reversal_ignores_small_changes():
    assert audit.reversals([[0], [.11], [.05], [.2], [0]]) == 1


def test_pinned_results_and_matched_losses():
    d = audit.audit()
    assert d == json.loads((audit.ROOT/'results.json').read_text())
    primary = d['panels']['cl803_ready_replication']
    changes = primary['changes']
    assert changes['all']['displaced'] == changes['expired_2']['displaced'] == [80317, 80318, 80321, 80325]
    assert changes['matched_limiting']['gained'] == [80307]
    for row in primary['rows']['online']:
        if row['seed'] in changes['all']['displaced']:
            assert row['follow'] >= 25 and not row['held_ready'] and row['last4_path'] < .01
