"""Check the integrated spin trial, exact openings, support and timing denominators."""
from pathlib import Path

from scripts.experimental import tt1393_chop_overlap as overlap
from scripts.experimental.tt4_transfer_trial import _hash, _read

receipt = overlap.audit
live, control = receipt.live, receipt.control


def test_drive_requires_a_previous_real_chop():
    select = live.S.select
    args = 2, [.23, -1.25, .98, 3.6], [[0., 0., 15.], [-12., 0., 13.]]
    fallback = dict(style='chop', preview={})
    effective = dict(style='chop', preview=dict(post_component=12.))
    calls = [select(dict(reply_seed=i), *args, effective)[0] for i in range(200)]
    assert {'drive', 'normal', 'chop'} == set(calls)
    assert all(select(dict(reply_seed=i), *args, fallback)[0] != 'drive' for i in range(200))


def test_game_checks_and_physical_overlap():
    prior = _read(control.PLAN)
    plan = _read(live.PLAN)
    assert all(plan[k] == prior[k] for k in ('deck', 'indices', 'start', 'spin_gate'))
    assert all(_hash(Path(f)) == h for f, h in plan['pins'].items())
    relation = _read(overlap.ROOT/'summary.json')
    assert all(_hash(Path(f)) == h for f, h in relation['pins'].items())
    assert relation['rows'] == overlap.compare()
    assert relation['unchanged'] == 9
    assert set(relation['possible']).isdisjoint(relation['selected'])


def test_earned_sequences_and_unanswered_request():
    outcome = _read(receipt.ROOT/'summary.json')
    assert _hash(Path(receipt.__file__)) == outcome['script']
    assert all(_hash(Path(f)) == h for f, h in outcome['pins'].items())
    assert outcome['matched'] == receipt.matched()
    assert all(p['shared'] for p in outcome['matched'])
    for label, module in (('prior', control), ('current', live)):
        source = receipt.audit.inspect(module)
        source.update(simultaneous=receipt.distribution(receipt.observations(module, source)),
                      unanswered=receipt.unanswered(module))
        assert outcome[label] == source
    current = outcome['current']
    assert receipt.audit.gate(current) == outcome['gate']
    assert sum(outcome['gate'].values()) == 2 and not outcome['passed']
    missed, = current['unanswered']
    assert missed['key'] == [11, 0, 3] and not missed['physical_contact']
    assert current['placement']['unsupported'] == 0
    groups = current['simultaneous']['groups']
    assert groups['chop'] == [2, 4] and groups['follows_drive'] == [2, 2]
    assert groups['far_change20_multi'] == [4, 8]
    assert groups['table_change20_pace_multi'] == [3, 4]
    assert groups['pair'][1] == current['changes']['n'] == 13
    for r in current['simultaneous']['rows']:
        assert ('pair' in r['groups']) == (r['key'][2] > 1)
        if r['changes'] is None:
            assert 'multiple' not in r['groups']
