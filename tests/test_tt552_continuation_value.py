from scripts.experimental import tt552_continuation_value as v


def test_all_terminal_and_successor_roles_follow_actual_data():
    p=v.check()
    a=v.randomized(p['practice'])
    assert len(a)==28 and len(set(r['group'] for r in a))==8
    assert sum(r['successor'] is None for r in a)==1
    assert all(r['unweighted_next']==0. for r in a if r['successor'] is None)
    assert sum(r['action']==0 for r in a)==6


def test_not_promoted_and_exact_fit_retained():
    a=v._read(v.GATE)
    r=v._read(v.ROOT/'rejected-fit.json')
    assert a['cross_release']['TD']['rms']>a['cross_release']['mean']['rms']
    assert a['external']['TD']['rms']<a['external']['mean']['rms']
    assert not a['go_to_native'] and not r['admitted'] and not v.MODEL.exists()
    assert sum(len(f['scored']) for f in r['folds'])==168
    assert len(r['external_actual'])==34
