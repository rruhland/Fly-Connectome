from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from scripts.experimental import tt261_sector_opponent as fixed
from scripts.experimental import tt263_reactive_opponent as reactive


def test_portfolio_is_separate_by_reception_weighted_and_matches_paired_first():
    card = dict(id=1, seed=32, reply_seed=22)
    new = dict(card, reply_seed=99)
    assert reactive.portfolio(card, 0) == reactive.portfolio(new, 0)
    assert reactive.portfolio(card, 1) != reactive.portfolio(new, 1)
    counts = Counter()
    for j in range(1200):
        choices = reactive.portfolio(card, j)
        counts[choices[0]['sector']] += 1
        assert len({r['sector'] for r in choices}) == len(reactive.SECTORS)
        assert [r['rank'] for r in choices] == list(range(len(reactive.SECTORS)))
    assert all(abs(counts[s]/1200 - f) < .045 for s,f in zip(reactive.SECTORS,reactive.WEIGHTS,strict=True))
    for sec in reactive.SECTORS:
        c = dict(card, commission_sector=sec)
        order = reactive.portfolio(c, 0)
        assert order[0]['sector'] == sec
        assert order[0]['target'] == list(fixed.draw(c, 0))
        assert reactive.portfolio(c, 1) == reactive.portfolio(card, 1)


def test_first_feasible_locks_and_preserves_preassigned_request():
    p = reactive.ReactivePartner.__new__(reactive.ReactivePartner)
    p.flight = SimpleNamespace(path=lambda: np.ones((42, 10)))
    card = dict(seed=149, reply_seed=350)
    portfolio = reactive.portfolio(card, 0)
    first = portfolio[0]
    p.requests = [dict(leg=0,reception=0,sector=first['sector'], target=first['target'],
                       portfolio=portfolio,selected_index=None,selected_sector=None,selected_target=None)]
    attempted = []

    def candidate(self, target, *args, **kwargs):
        r = self.requests[-1]
        s = r['sector']
        attempted.append(s)
        picked = s == portfolio[1]['sector']
        note = {k:1 for k in ('windows','verified','native_first_bounce_candidates',
                               'same_sector_geometry_candidates','qualified_candidates')}
        return ('stroke' if picked else None), note

    with patch.object(fixed.SectorPartner, '_plan', candidate):
        shot, result = p._plan(np.array(first['target']),None,None,.1)
        later, refresh = p._plan(np.array(first['target']),None,None,.2)
    assert shot == later == 'stroke'
    assert attempted == [portfolio[0]['sector'], portfolio[1]['sector'], portfolio[1]['sector']]
    assert result['selected_index'] == 1 and refresh['selected_previously']
    assert p.requests[0]['target'] == first['target'] and p.requests[0]['commit_time_s'] == .1


def test_stationary_receipts_retain_alternatives_and_true_crossings():
    from scripts.experimental.tt263_reactive_commission import OUT
    from scripts.experimental.tt4_transfer_trial import _read

    study = _read(OUT)
    prior, new = study['summary']['paired'], study['summary']['fresh']
    assert sum(p['fixed_legal'] for p in study['paired_comparison']) == 14
    assert prior['games_with_legal_opening'] == 20 and prior['legal_alternatives'] == 8
    assert new['games_with_legal_opening'] == 12 and new['actual_support']['high'] == 2
    assert sum(s != 'core' and n for d in (prior,new) for s,n in d['actual_support'].items()) == 16
    assert prior['failures_after_legal_feed'] == new['failures_after_legal_feed'] == 0
