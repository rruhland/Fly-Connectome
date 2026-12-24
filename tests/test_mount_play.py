import json
import pytest
from scripts.continual import mount_play_score as study
from scripts.continual.flight_lessons_score import load


def test_cl981_independent_estimates_and_restoration():
    model = json.loads(study.learn.MODEL.read_text())
    for g in range(4):
        queue = list(study.run.offers(g))
        assert queue[0][2]==queue[4][2]!=queue[2][2]==queue[6][2]
        assert len({place[1] for key,place,w in queue})==9
    x = [.3,188.,250.,310.,120.,4.]
    entries = [(x,1.5),(x,1.25)]
    for k in study.ROLES:
        est,w = study.rebuild(x,entries,k,model)
        assert est==pytest.approx(study.run.read(model,entries,x,k))
    assert study.rebuild(x,entries,'first',model)[0]==1.5


def test_cl981_paired_scores():
    d = load(study.ROOT/'results.json',set())
    for k,v in d['groups'].items():
        assert len(v)==32 and len(d['waits'][k])==4
        assert all(r['offer']>=r['stored'] for r in v)
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
