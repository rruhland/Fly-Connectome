import json
from scripts.continual import assisted_opening_score as audit


def test_teacher_delivery_and_unassisted_afterward():
    g,h=audit.load(False)
    d=json.loads((audit.teacher.ROOT/'results.json').read_text())
    assert dict(audit.grade(g),groups=g,hashes=h)==d
    for k in audit.teacher.ROLES:
        assert len(g[k])==16
        for r in g[k]:
            assert r['requested']==r['fulfilled']>0 and not r['clipped'] and not r['post']
    assert d['passed']


def test_plan_recreation():
    s=audit.teacher
    a,b=next(s.original(0))
    rows=s.sim.play.read(s.ROOT/'part-0.json.gz')
    for k,r in zip(s.ROLES,rows[:2],strict=True):
        assert r['plan']==s.teacher(a,b,k)
