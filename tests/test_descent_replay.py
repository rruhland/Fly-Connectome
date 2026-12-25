from scripts.continual import descent_replay as study
from scripts.continual.flight_lessons_score import load


def test_cl991_same_evidence_no_activation():
    d = load(study.ROOT/'results.json',set())
    prior = study.sim.play.read(study.source.path(2))
    before = next(r for r in prior if r['seed']==98924 and r['role']=='chain')
    after = study.sim.play.read(study.ROOT/'hold.json.gz')
    assert all(d[k]==v for k,v in study.compare(before,after).items())
    assert not study.permit(before['detections'][:d['matched']])
    assert d['before']['different']>0 and d['after']['different']==0
    assert d['after']['excursion']==0
