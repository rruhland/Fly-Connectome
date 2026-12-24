import json
from pathlib import Path

import pytest

from scripts.continual import flight_error as job, flight_error_score as score


def observe(t, velocity):
    return dict(now=t, shaft=None if velocity is None else dict(y=.02, vy=velocity))


def report(n, aim=None, cue=None):
    return dict(effect=dict(n=n, cue=cue), readout=None if aim is None else dict(aim=aim))


@pytest.mark.parametrize('kind,sign', [('original',0), ('center',0), ('learn',1), ('both',1), ('reverse',-1)])
def test_next_observation_only(kind, sign):
    model = job.Error(kind)
    original = observe(0., .02)
    model.receive(original, report(1, 0.))
    model.receive(observe(.1, .04), report(1, 0.))
    current = observe(.3, .06)
    assert model.request(current)[1]['bias'] == 0.
    assert model.receive(current, report(2))['residual'] == pytest.approx(.03)
    changed, term = model.request(observe(.33, .06))
    assert term['bias'] == pytest.approx(.01*sign)
    assert changed['shaft']['vy'] == pytest.approx(.06+term['center']+.01*sign)
    assert current == observe(.3, .06) and original == observe(0., .02)


@pytest.mark.parametrize('t,cue', [(.39,None), (.34,dict(at=.30))])
def test_expired_or_ambiguous_label(t, cue):
    m = job.Error('both')
    m.receive(observe(0., .1), report(1, 0.))
    assert m.receive(observe(.3, None), report(2)) is None
    assert m.receive(observe(t, .05), report(2, cue=cue)) is None
    assert m.mass == 2


def test_record():
    r = json.loads((job.ROOT/'results.json').read_text())
    for p, h in r['hashes'].items():
        assert score.base.digest(Path(p)) == h
    assert all(r[k] == v for k,v in score.grade(r['groups'], r['waits'], r['holds']).items())
    assert r['checks']['original']['total'] and not r['passed']
    assert r['effects']['center']['active']['net'] == 0
    for k in job.ROLES:
        assert len(r['groups'][k]) == 8 and len(r['waits'][k]) == 4
        assert not any(w['allowed'] or w['wrote'] for w in r['waits'][k])
