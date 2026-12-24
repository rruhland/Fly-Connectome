from scripts.continual import edge_history_score as audit
from scripts.continual.flight_lessons_score import load


def test_release_appearance_evidence():
    data = load(audit.ROOT/'results.json',set())
    a,b = [audit.sim.play.read(audit.ROOT/f'{name}.json.gz')['rows'] for name in ('prefix','challenge')]
    audit.verify(a,b)
    for row in a+b:
        assert all(0<=t-prior<=.4 for prior,t in row['roles']['history']['reuse'])
    assert data['scores']==audit.grade(a,b)
