import numpy as np
from scripts.continual import motor_neighborhood as group,motor_neighborhood_score as audit
from scripts.continual import earned_vote as vote,earned_vote_trials as job


def test_consensus_and_recall():
    d = group._read(group.ROOT/'results.json.gz')
    assert all(group.digest(k)==v for k,v in d['pins'].items())
    assert all(d[k]==v for k,v in audit.compare(d['rows']).items())
    assert all(len(set(r['sources']))==5 for r in d['rows'])
    assert sum(len(r['stable'])>0 for r in d['faults'])==sum(d['stable'])
    for v in d['scores'].values():
        assert v['legal']==45+v['saved']-v['displaced']
        assert v['stable']==v['opening']['stable']+v['later']['stable']


def test_unobserved_results_cannot_affect_updates():
    d = group._read(group.ROOT/'results.json.gz')
    for seed in job.SEEDS:
        a,b,steps = job.train(d['rows'],seed)
        hidden = [dict(r,outcomes=[v if j==step['chosen'] else None for j,v in enumerate(r['outcomes'])])
                  for r,step in zip(d['rows'],steps)]
        ax,bx,trace = job.train(hidden,seed)
        assert trace==steps
        np.testing.assert_array_equal(a,ax)
        np.testing.assert_array_equal(b,bx)
        assert all(r['other']!=r['chosen'] for r in trace)


def test_vote_is_per_cycle_and_centered():
    g = vote.Reliability()
    sources = [2,8,16,32,56]
    g.observe(sources,0,False)
    assert g.n==1 and g.read()[2]<0 and abs(g.read().sum())<1.e-9
    u = np.random.default_rng(383).uniform(-.8,.8,(5,46,5))
    np.testing.assert_array_equal(vote.command(u,np.zeros(5)),np.median(u,axis=0))
    v = g.read()[sources]
    batch = vote.command(u,v)
    np.testing.assert_allclose(batch,np.stack([vote.command(x,v) for x in u.transpose(1,0,2)]),atol=1.e-14)
    assert abs(batch).max()<=.8


def test_practice_and_transfer_counters():
    from scripts.continual import earned_vote_score as results
    d = job._read(job.ROOT/'results.json.gz')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    assert all(d[k]==v for k,v in results.assess(d['panels']).items())
    for r in d['pool'].values():
        for base in ('center','imitation','median'):
            assert r['legal']==d['pool'][base]['legal']+len(r[base]['saved'])-len(r[base]['lost'])
