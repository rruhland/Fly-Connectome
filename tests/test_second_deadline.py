from scripts.continual import second_deadline_score as audit
from scripts.continual.flight_lessons_score import load


def test_successive_arrivals():
    d = load(audit.ROOT/'results.json',set())
    counts = dict.fromkeys(audit.ROLES,0)
    for g in range(4):
        for row in audit.sim.job.sim.play.read(audit.ROOT/f'part-{g}.json.gz'):
            counts[row['role']] += audit.check(row,None)
    assert counts==d['audited'] and min(counts.values())>0
    assert audit.decide(d)==d['checks']
    assert all(d['checks'].values())==d['advance']
