import json
from scripts.continual import mount_credit_score as audit


def test_interventions_start_with_public_requests():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    for k,v in audit.grade(d['groups'],d['waits']).items():
        assert v==d[k]
    for role,g in d['groups'].items():
        for r in g:
            if r['difference']['write'] is not None:
                assert r['request']<=r['difference']['write']
            if role=='plain':
                assert r['request'] is None
