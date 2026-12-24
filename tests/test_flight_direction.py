import json
from scripts.continual import flight_direction_score as audit


def test_public_direction_only_and_intervention_timing():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert dict(audit.grade(d['groups'],d['waits']),groups=d['groups'],waits=d['waits'],hashes=d['hashes'])==d
    for k in audit.study.ROLES:
        n=0
        for i in range(4):
            for r in audit.sim.play.read(audit.study.path(k,i)):
                n+=len(audit.validate(r))
        assert n==d['scores'][k]['used']
        assert d['scores'][k]['same_second']==24
