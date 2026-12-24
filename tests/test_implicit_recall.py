from collections import Counter
from scripts.continual import implicit_recall as study
from scripts.continual.flight_lessons_score import load


def test_return_without_a_boundary_signal():
    key = (1,1,0,0)
    learner = study.Recall({key:[10.,10]},Counter({study.symbol([key]):500}))
    for _ in range(100):
        learner.forecast([(3,0,0,1)])
        learner.observe([((3,0,0,1),0.)])
    assert learner.p<.1
    for _ in range(8):
        learner.forecast([key])
        learner.observe([(key,1.)])
    assert learner.p>.9
    assert learner.prior[key]==[10.,10]


def test_recompute_task_switches():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    for r in d['rows']:
        assert all(r[k]['all']['n']>30 for k in study.BLOCKS)
