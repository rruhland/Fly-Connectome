from scripts.continual import roll_gap_score as study
from scripts.continual.flight_lessons_score import load


def test_cl985_reconstruct_roll_updates():
    rows = study.sim.play.read(study.run.path(0))
    assert len(rows)==14
    assert sum(study.verify_roll(r)['away'] for r in rows)>0


def test_cl985_regrade():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for k in study.ROLES:
        assert len(d['groups'][k])==24 and len(d['waits'][k])==4
        for u,entry in d['changes'][k].items():
            m = entry['motion']['matched']
            assert m['learner']['seconds']==m['base']['seconds']
            assert entry['change']['pair']['net']==d['scores']['all'][k]['pair']-d['scores']['all'][u]['pair']
