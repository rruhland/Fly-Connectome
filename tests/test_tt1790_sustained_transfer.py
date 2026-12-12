from statistics import mean

from scripts.experimental import tt1791_sustained_audit as A
from scripts.experimental.tt4_transfer_trial import _read

R, X = A.R, A.X


def test_frozen_controls_and_unfamiliar_dynamics():
    prior, plan = R.P.check(), _read(R.PLAN)
    assert set(prior['seeds']).isdisjoint(plan['seeds'])
    assert plan['priors']==prior['priors']
    for key in R.ARMS:
        assert plan['arms'][key]==prior['arms'][key]
    for cfg in plan['physics'].values():
        for name in ('stiffness','damping','mass','friction','mean_mps','gust_mps',
                     'gain','armature','strength','tau_ms','half_play_counts'):
            assert all(cfg[name]!=other[name] for other in prior['physics'].values())


def test_sustained_action_reconstruction_and_censoring():
    out = A.analyze()
    assert out==_read(R.ROOT/'summary.json')
    assert not out['all_span_reach_ten']
    c,d = [out['profiles'][k]['rows'] for k in ('C','D')]
    assert c['original']['collider']=='learner_handle'
    assert c['game_free']['cap_reached'] and c['span_free']['cap_reached']
    assert d['span_free']['reason']=='rim_or_underside'
    assert d['span_free']['missing_packets']==list(range(6))
    assert d['original']['first_change_vs_game_free'] is None
    for group in (c,d):
        for k,v in group.items():
            assert v['count']==v['score']
            assert v['cap_reached']==(v['ticks']==R.CAP[k])
            errors = v['errors_mm']
            expected = mean(errors[:10]) if len(errors)>=10 else None
            assert v['mae10_mm']==expected


def test_controls_preserve_release_and_change_only_named_settings():
    baseline, plan = _read(R.PLAN), _read(X.PLAN)
    assert set(plan['seeds'])=={baseline['seeds'][1]}
    old = baseline['physics']['D']
    for key,expected in [('driveC',set(X.DRIVE)),('still',{'mean_mps','gust_mps'})]:
        assert {k for k,v in plan['physics'][key].items() if old[k]!=v}==expected
    assert A.analyze(X)==_read(X.ROOT/'summary.json')
