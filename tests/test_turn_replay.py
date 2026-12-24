from scripts.continual import turn_replay as study
from scripts.continual.flight_lessons_score import load


def test_revisions_between_requests():
    assert study.fraction(3,7,9)==0
    assert study.fraction(3,7,6)==.25
    assert study.fraction(3,7,-1)==1
    assert study.fraction(7,3,4)==.25
    assert study.fraction(7,7,3)==0


def test_rebuild_command_prior_and_motion():
    d = load(study.ROOT/'results.json',set())
    model = study.train(d['training'])
    assert d['model']==model
    assert not {r['seed'] for r in d['training']}.intersection(r['seed'] for r in d['testing'])
    assert all(d[k]==v for k,v in study.grade(d['training'],d['testing'],model).items())
