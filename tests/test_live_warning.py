import numpy as np
from scripts.continual import live_warning as job


def test_memory_roles():
    memory = {k:job.Depth(k) for k in job.ROLES}
    for m in memory.values():
        assert m.read()==.32
        m.write(m.read(),.38)
    assert memory['latest'].read()==memory['carry'].read()>.32
    assert memory['frozen'].read()==memory['fixed'].read()==.32
    for m in memory.values():
        m.write(m.read(),.98)
    assert memory['latest'].read()<memory['carry'].read()
    for y in (-100.,100.):
        for m in memory.values():
            for _ in range(20):
                m.write(m.read(),y)
                assert 0.<=m.read()<=.64


def test_landing_is_public_and_directional():
    packet = np.array([0.,-1.55,.97,0.,3.7,1.8])
    untouched = packet.copy()
    depth = job.landing(packet)
    assert job.landing(packet+[0.,0.,0.,0.,.12,.20])>depth
    np.testing.assert_array_equal(untouched,packet)


def test_full_game_scores():
    from scripts.continual import live_warning_score as score
    assert score.report()==job._read(job.ROOT/'results.json')


def test_omit_only_one_update():
    from scripts.continual import one_observation as omit
    m = omit.Omit()
    f = np.arange(6.)
    for i in range(22):
        total = m.memory.total.copy()
        m.write(f,np.ones((6,2)),f+1.,None)
        assert np.array_equal(total,m.memory.total)==(i==19)
    assert m.memory.n==21


def test_exact_prefix_and_replay():
    from scripts.continual import one_observation_score as score
    assert score.report()==job._read(score.ROOT/'results.json')
