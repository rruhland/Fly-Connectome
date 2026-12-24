from scripts.continual import paired_turns as study
from scripts.continual.flight_lessons_score import load


def test_fast_turns_include_short_pauses():
    assert study.changes([0.,1.,0.,0.,0.,1.,1.,1.,1.,0.])==dict(turns=3,fast=1)
    assert study.changes([0.,.02,0.,.02,0.])==dict(turns=0,fast=0)


def test_paired_durations_and_scores():
    d = load(study.ROOT/'results.json',set())
    for k,n in [('scene',24),('grip',20)]:
        v = d['panels'][k]
        assert len(v['data'])+len(v['skip'])==n
        for r in v['data']:
            a,b = [r['matched'][u]['measured']['seconds'] for u in ('learner','reset')]
            assert a==b==min(r['complete'][u]['measured']['seconds'] for u in ('learner','reset'))
    assert all(d[k]==v for k,v in study.grade(d['panels']).items())
