import json
from scripts.continual import short_energy as study, ball_law_score as check


def test_height_threshold_matches_discrete_flight_including_split_steps():
    for offset in (0.,.2,.8):
        impact = (200+offset)*study.DT
        minimum = study.launch(impact)
        def rise(v):
            z = v*(study.tick(impact)*study.DT-impact)
            while v>study.GRAVITY*study.DT:
                v -= study.GRAVITY*study.DT
                z += v*study.DT
            return z
        assert rise(minimum-.00001)<.045<rise(minimum+.00001)


def test_preserve_the_denominator_and_original_scores():
    d = json.loads((study.ROOT/'results.json').read_text())
    previous = json.loads((check.ROOT/'results.json').read_text())
    assert check.screen(previous)==previous['screen']
    for k,rows in d['groups'].items():
        assert study.grade(rows,d['cap'])==d['scores'][k]
        assert len(rows)==32
        assert sum(r['starts'] for r in d['scores'][k])==26
        assert sum(r['active'] for r in d['scores'][k])==previous['all'][k]['second']
        assert d['scores'][k][0]['over']==5
