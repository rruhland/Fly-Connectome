import json
import pytest
from scripts.continual import pivot_play_score as study
from scripts.continual.flight_lessons_score import load


def test_cl983_likelihood_and_first_match():
    old = json.loads(study.base.learn.MODEL.read_text())
    model = json.loads(study.run.SOURCE.read_text())['model']
    x = [.3,188.,250.,310.,120.,4.]
    y = [.32,185.,247.,308.,119.,3.]
    entries = [(x,2.),(y,-.2)]
    for k in study.ROLES:
        for value in (x,y,None):
            pred,_ = study.rebuild(value,entries,k,old,model)
            assert pred==pytest.approx(study.run.read(model,old,entries,value,k))
    assert study.rebuild(x,entries,'first',old,model)[0]==2.


def test_cl983_restore_and_regrade():
    d = load(study.ROOT/'results.json',set())
    assert d['parts']['returning']['scores']['recall']['n']==4
    assert d['parts']['later']['scores']['recall']['n']==16
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())


def test_cl983_feedback_from_zero_active_hits():
    """Removing the failed attempt alone recovers the fixed control on 98311."""
    import gzip

    old = json.loads(study.base.learn.MODEL.read_text())
    model = json.loads(study.run.SOURCE.read_text())['model']
    with gzip.open(study.ROOT/'part-1.json.gz') as stream:
        rows = [r for r in json.load(stream) if r['role']=='first']
    assert [r['seed'] for r in rows[:4]]==[98308,98309,98310,98311]
    entries = [(r['x'],r['lesson']['adjusted']-sum(r['prefix']['origin'])) for r in rows[:3]]
    x = rows[3]['x']
    with_failure = study.rebuild(x,entries,'first',old,model)
    without = study.rebuild(x,entries[:2],'first',old,model)
    assert with_failure[1]>.99 and without[1]<.5
    groups = load(study.ROOT/'results.json',set())['groups']
    first,fixed = ({r['seed']:r for r in groups[k]} for k in ('first','fixed'))
    assert not any(first[98310]['active'])
    assert with_failure[0]==pytest.approx(first[98311]['estimate'])
    assert without[0]==pytest.approx(fixed[98311]['estimate'])
    assert sum(first[98311]['active'])==22 and not any(fixed[98311]['active'])
