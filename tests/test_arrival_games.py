import numpy as np
from scripts.continual import arrival_games as live,arrival_writes as writes,arrival_limits
from scripts.continual import arrival_write_score as exposure,successor_score as later


def test_next_slot_loads_prior_only_for_same_role_and_panel():
    for panel in (0,1):
        assert live.Session(panel,0,'online').start==103
        assert live.Session(panel,3,'frozen').start==103
        for slot in range(1,4):
            learner = live.Session(panel,slot,'online')
            with np.load(live.folder(panel,slot,'online')/'observer.npz') as z:
                assert learner.start==z['before']>103


def test_single_class_and_mirror_at_equal_distance():
    history = writes.Histories()
    x = np.array([0.,.1,1.4,.05,-4.2,-1.])
    h = dict(x=x,q=np.zeros(6),ref=np.zeros(6))
    initial = history.choose(h)
    target = initial['frozen'][2]+[.01,0.,-.01,0.,.1,0.]
    history.add(x,target,False)
    changed = history.choose(h)
    assert history.counts()==[0,1]
    np.testing.assert_array_equal(changed['wins'][2],initial['online'][2])
    np.testing.assert_array_equal(changed['faults'][2],changed['online'][2])
    np.testing.assert_allclose(changed['online'][2]+changed['mirror'][2],2*changed['frozen'][2])
    history.add(x,target,True)
    assert history.counts()==[1,1]


def test_live_checks_and_phase_partition():
    limits = arrival_limits.report()['players']
    for name,d in limits.items():
        assert sum(d[t]['n'] for t in ('first','later'))==d['total']
        assert sum(d[t]['counts']['legal'] for t in ('first','later'))==d['total']-28
        if name!='stock':
            assert min(d[t]['margin_ms'] for t in ('first','later'))>0


def test_preregistered_comparisons_include_all_assigned_inputs():
    d = exposure.report()
    assert [p['n'] for p in d['panels']]==[15,13]
    assert d['faster'] and not d['carry']
    assert not d['benefit_from_wins'] and not d['benefit_from_faults']
    s = later.report()
    assert not s['coverage'] and not s['damage']
    for p,r in zip(s['panels'],d['panels'],strict=True):
        assert p['first']['n']==r['n']
        for phase in ('first','later'):
            assert p[phase]['any']['legal']>=p[phase]['first']['legal']
            assert not p[phase]['any']['displaced']
