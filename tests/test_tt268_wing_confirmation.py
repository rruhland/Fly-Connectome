from scripts.experimental import tt267_wing_curriculum as source, tt268_wing_confirmation as confirmation
from scripts.experimental.tt29_rally_physics import measured_launches
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_twelve_unconditioned_fresh_measured_launches_use_exact_two_banks():
    p = _read(confirmation.PLAN)
    seen = _read(source.PLAN)
    cards = p['assessment']
    assert len(cards) == len({c['id'] for c in cards}) == 12
    assert not {'teacher_phase','commission_sector','diagnostic_target'} & set().union(*(set(c) for c in cards))
    used = {c['id'] for c in seen['practice']+seen['assessment']}
    assert not used & {c['id'] for c in cards}
    measurements = measured_launches(source.FEEDS)
    def signature(i):
        return tuple(v for k,v in sorted(measurements[i].items()) if k!='id')
    current = {signature(c['id']) for c in cards}
    assert len(current)==12
    assert not current & {signature(i) for i in used}
    assert len({c[k] for c in cards for k in ('seed','reply_seed')})==24
    assert p['banks']=={k:_hash(v) for k,v in confirmation.BANKS.items()}


def test_distribution_keeps_zeros_and_counts_both_players():
    def game(x,y):
        return dict(score={'learner':x,'opponent':y},runtime_cpu_s=1.)
    scores = confirmation.distribution([game(0,0),game(4,5),game(23,24),game(120,120)])
    assert scores['zeros'] == 1 and scores['median'] == 13.5
    assert scores['all_opponent'] == [0,5,24,120]
    assert scores['fraction_at_least'] == {'1':.75,'5':.5,'15':.5,'30':.25,'100':.25}
