import numpy as np
from scripts.continual import midcourse as pilot,midcourse_score as score


def test_rebuild_applies_clipping_each_cycle():
    limits = np.array([[1.]*5,[-1.]*5,[1.]*5])
    q = np.full(5,.8)
    u = np.array([[.7]*5,[-.5]*5])
    np.testing.assert_array_equal(pilot.reset_ref(np.eye(5),u,q,limits),np.full(5,.5))
    np.testing.assert_array_equal(pilot.reset_ref(np.eye(5),[],q,limits),q)


def test_choose_lower_motion_error_with_original_on_tie():
    class Immediate:
        def step(self,prev,q,before,current,goal):
            return goal
    limits = np.array([[.05]*5,[-1.]*5,[1.]*5])
    u = np.tile([.5,-.4,.3,-.2,.1],(6,1))
    stored = np.eye(5)[::-1]
    q = pilot.motor.reconstruct(np.stack([stored]),u,np.zeros(5),limits)[0]
    assert pilot.choose(Immediate(),q,u,limits,stored)[0]==1
    assert pilot.choose(Immediate(),q,u,limits,np.eye(5))[0]==0


def test_recover_paired_comparisons():
    assert score.report()==pilot._read(pilot.ROOT/'results.json')


def test_selection_reissued_from_prefix_only():
    d,_ = pilot.trial.job.practice.load(set())
    model,_ = pilot.motor.fit(d['q'][:,0],d['ref'])
    limits = pilot.game.motor.Motor(False).limits
    for slot in range(4):
        data = pilot._read(pilot.ROOT/f'case-{slot}.json.gz')
        for r in data['rows']:
            base = r['trials']['factual']
            for record in r['records'][1:]:
                t = record['t']
                selected,errors = pilot.choose(model,np.array(base['enc'][:t+1]),np.array(base['sent'][:t]),
                                               limits,np.asarray(data['stored']))
                assert ('original','stored')[selected]==record['keys']['public']
                np.testing.assert_allclose(errors,record['errors'],atol=1.e-12)
                for role in ('original','stored','supplied'):
                    trial = r['trials'][role+str(t)]
                    assert trial['sent'][:t]==base['sent'][:t]
                    assert trial['enc'][:t+1]==base['enc'][:t+1]
