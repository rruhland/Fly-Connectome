from scripts.continual import visible_ready as proof
from scripts.continual.flight_lessons_score import load


def test_observation_is_causal():
    data = load(proof.ROOT/'results.json',set())
    for row in data['rows']:
        for c in proof.CUTS:
            allowed = [p for p in row['locks'] if p['now']<=c/1000]
            assert proof.inspect(allowed,c)==row['readings'][str(c)]
    for k,results in data['stats'].items():
        for c in proof.CUTS:
            assert proof.grade(data['rows'],k,c)==results[str(c)]
