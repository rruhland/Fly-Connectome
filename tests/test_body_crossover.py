import numpy as np

from scripts.continual import body_crossover as study,body_crossover_score as review


def test_source_commands_cannot_label_themselves():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    q = np.zeros((3,5))
    u = np.zeros((3,5))
    original = study.learn(limits,np.zeros(5),q,u)
    np.testing.assert_allclose(original,1./len(study.GRID))
    u[-1] = .4
    np.testing.assert_array_equal(original,study.learn(limits,np.zeros(5),q,u))
    u[0,2] = .3
    updated = study.learn(limits,np.zeros(5),q,u)
    assert updated[0,2]>updated[-1,2]
    np.testing.assert_array_equal(original[:,[0,4]],updated[:,[0,4]])


def test_account_for_lost_wins_and_repeated_launches():
    d = study.worker._read(study.ROOT/'results.json')
    assert len(d['rows'])==105 and len({x['game'] for x in d['rows']})==24
    assert review.grade(d['rows'])=={k:d[k] for k in ('metrics','passed')}
    s = d['metrics']['all']
    assert all(len(m['wins'])-len(m['losses'])==s['bounce']['legal']-m['legal'] for m in s.values())
    assert s['current']['without']==8 and len(s['current']['losses'])==3
