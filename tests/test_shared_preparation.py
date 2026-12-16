import numpy as np
from scripts.continual import shared_preparation as job,shared_preparation_score as audit


def test_response_motion_contrasts():
    d = job.phase._read(job.ROOT/'results.json')
    assert all(job.digest(p)==h for p,h in d['pins'].items())
    keys = set()
    for role,rows in d['rows'].items():
        assert d['scores'][role]==audit.summary(rows)
        items = {tuple(r['key']) for r in rows}
        assert len(items)==12 and (not keys or keys==items)
        keys = items
        for r in rows:
            assert not r['clean'] or (r['hit'] and r['same'] and not r['blocked'])
            assert r['rescue']==(r['stable'] is not None)
            assert not r['stable'] or r['clean']


def test_comparison_at_common_precontact_tick():
    def trial(z):
        return dict(at=15.2,gap=[0.]*5,track=[dict(t=t,q=[t*z]*5) for t in (13,14,15)])
    e = audit.errors(trial(.2),trial(.1))
    np.testing.assert_allclose(e['position'],1.4)
    np.testing.assert_allclose(e['rate'],.1)
