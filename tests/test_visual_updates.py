import pytest
from scripts.continual import visual_updates_score as study
from scripts.continual.flight_lessons_score import load


def test_filter_learns_from_surprise_and_handles_absence():
    f = study.run.Filter(True)
    f.update(f.read([],7.),{'adjusted':None},[])
    empty = dict(side=None,wrist=None)
    assert f.entries==[None]
    f.update(f.read([empty],0.),{'adjusted':1.},[])
    link = dict(side=1.,wrist=None)
    cue = f.read([empty,link],0.)
    assert cue['estimate']==2.
    f.update(cue,{'adjusted':2.3},[])
    x,v = f.entries[-1]
    assert x==pytest.approx(2.2)
    assert 0<v<study.run.NOISE
    f.update(cue,{'adjusted':-2.},[])
    assert -2<f.entries[-1][0]<-1.9


def test_silent_schedule_and_regrade():
    for g in range(4):
        seq = list(study.run.offers(g))
        assert len(seq)==11
        for block,i in enumerate((1,6)):
            assert seq[i][0][1] is None and seq[i+1][0][1] is not None
            assert (seq[i][1][1]==seq[i+1][1][1])==study.run.overlap(g,block)
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    assert d['parts']['silent']['scores']['filter']['n']==8
