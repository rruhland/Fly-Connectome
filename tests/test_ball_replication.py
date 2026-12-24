import json
from scripts.continual import ball_replication_score as audit


def test_factorial_replication():
    d=json.loads((audit.panel.ROOT/'results.json').read_text())
    groups,h=audit.primary.load(False,panel=audit.panel,streams=8)
    assert dict(audit.grade(groups),groups=groups,hashes=h)==d
    assert d['repeats']['scores']['plain']['n']==48
    assert d['initial']['scores']['carry']['applied']==0
    for g in range(4):
        for (a,x,i),(b,y,j) in zip(audit.panel.cases(g),audit.panel.cases(g+4),strict=True):
            assert all(a[k]==b[k] for k in ('swap','flex','mode'))
            assert i==j and x!=y and a['seed']!=b['seed']
