import pytest

from scripts.continual.score import assess, compare, historical, retention


def test_audit_memory_advantage_and_interference():
    result = historical()
    pilot = result['tt892_fresh_adjustment']
    assert pilot['full']['locked']['carry_tied'] == 24
    assert pilot['full']['carry']['median'] == 47.5
    confirm = result['tt905_confirmation']
    assert confirm['full']['carry']['median'] == 40.5
    assert confirm['full']['locked']['carry_total_delta'] == 79
    assert confirm['full']['locked']['carry_delta_without_best_pair'] == 0
    assert confirm['full']['cold']['carry_delta_without_best_pair'] == 35
    assert confirm['first_matched_changes']['cold'] == dict(saves=3, losses=0, same=2)
    assert confirm['early']['cold']['carry_higher'] == 4
    earlier = result['tt2371_earlier']['other']
    assert (earlier['n'], earlier['retained'], len(earlier['losses']), len(earlier['gains'])) == (99,25,21,5)


def test_order_and_first_exposure_are_preserved():
    starts = [dict(id='b', scores=dict(carry=0, frozen=1, cold=2)),
              dict(id='a', scores=dict(carry=3, frozen=2, cold=0))]
    result = assess(dict(starts=starts, target=2, early=1))
    assert result['early']['carry']['first'] == 0
    assert result['early']['cold']['carry_delta_without_best_pair'] is None
    assert result['full']['cold']['gained_target'] == ['a']
    assert result['full']['cold']['lost_target'] == ['b']
    assert result['full']['frozen']['carry_delta_without_best_pair'] == -1
    for bad in [[], starts*2, [starts[0],dict(id='a',scores=dict(carry=1,frozen=1))],
                [dict(id='a',scores=dict(carry=float('nan'),cold=0))]]:
        with pytest.raises(ValueError):
            compare(bad, 1, 2)


def test_separate_rehearsal_from_retention():
    probes = [dict(id='practiced',before=True,after=True),
              dict(id='related',before=True,after=False),
              dict(id='improved',before=False,after=True)]
    result = retention(probes, ['practiced'])
    assert result['rehearsed']['retained'] == 1
    assert result['other']['losses'] == ['related']
    assert result['other']['gains'] == ['improved']
    with pytest.raises(ValueError):
        retention(probes*2, [])
