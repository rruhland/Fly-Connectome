import numpy as np
from scripts.continual import rolling_teacher as teacher, flex_transfer_lesson as lesson, shift_support


def test_earlier_access_requires_separated_opponent_shot():
    p = {'events':[dict(step=1,kind='contact',side=-1),dict(step=3,kind='separation'),
                   dict(step=6,kind='contact',side=1)]}
    s = dict(received=False,latch=False)
    assert not teacher.eligible(p,2,s)
    assert teacher.eligible(p,4,s)
    assert not teacher.eligible(p,4,dict(s,latch=True))
    assert not teacher.eligible(p,4,dict(s,received=True))
    assert not teacher.eligible(p,6,s)


def test_path_perturbations_preserve_integrated_effect_within_limits():
    stride = np.linspace(.02,.06,5)
    coeff = np.random.default_rng(42).normal(0,.001,(5,4,5))
    u = np.zeros((46,5))
    effect = teacher.movements(u,coeff,19,stride)
    np.testing.assert_allclose(effect.sum(1)*stride,coeff.sum(1))
    assert abs(teacher.movements(u,coeff*10000,19,stride)).max()==.8


def test_search_prefers_shared_solutions_and_stops():
    def evaluate(batch):
        award = np.zeros((len(batch),3),bool)
        award[:3,0] = True
        award[1:,1:] = True
        return dict(approach=np.zeros((len(batch),19)),departure=np.zeros((len(batch),9)),award=award)
    result = teacher.search(evaluate,np.zeros((46,5)),22,np.ones(5),5)
    assert len(result['steps'])==1 and result['steps'][0]['elite'][:3]==[1,2,0]
    assert sorted(s[2] for s in result['solutions'])==[1,2]


def test_lesson_changes_only_the_acquired_difference():
    base = np.full((46,5),-.1)
    paths = np.stack([base+.05,base-.03])
    u = np.full_like(base,.2)
    applied = lesson.apply((paths,base,15),u,15)
    np.testing.assert_allclose(applied,np.stack([u,u+.05,paths[0],u-.05,u-.03]))
    assert lesson.apply((paths,base,15),u+.59,15).max()==.8
    assert not lesson.use(2,None,{})
    assert not lesson.use(3,None,{'revision':{'length':4}})


def test_common_solution_is_stricter_than_pairwise_intersections():
    award = ~np.eye(3,dtype=bool)
    s = shift_support.coverage(award)
    assert s['pairs']==[1,1,1] and s['separate'] and not s['common']
    assert shift_support.coverage(award[:1])['uncovered']
    assert shift_support.coverage(np.ones((1,3),bool))['common']==1


def test_flight_sensitivity_uses_paired_signs_at_each_rate():
    from scripts.continual import phase_cost
    z = np.array([[[1.,1.002,.98],[.9,.901,.901]],[[.9,.9,np.nan],[.9,.9,.9]]])
    result = phase_cost.score(z)
    assert result['missing']==1 and result['over10']==[1,0]
    np.testing.assert_allclose(result['median'],[20,1])
    np.testing.assert_allclose(result['different_nominal_mm'],100.)
