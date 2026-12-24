from hashlib import sha256
from pathlib import Path
import json
from unittest.mock import patch
import pytest
from scripts.continual import scene_ready_score as audit


def test_evidence_and_retention_claim():
    d=json.loads((audit.run.ROOT/'results.json').read_text())
    for p,h in d['hashes'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==h
    for k,v in audit.grade(d['groups'],d['waits']).items():
        assert d[k]==v
    assert d['success'] and not d['multiple']
    for k,g in d['groups'].items():
        assert len(g)==40 and len(d['waits'][k])==4
        assert not any(r['wrote'] or r['allowed'] for r in d['waits'][k])
        if k=='bank':
            assert all(not r['matched'] for r in g if r['offer'] in (0,4))


def test_causal_replay_refuses_to_swap_histories():
    rows=audit.sim.play.read(audit.run.path('bank',0))
    cases=list(audit.study.cases(0))
    state=[]
    with patch.object(audit.sim.motor.long_offer,'LAST',59),audit.sim.play.engine(audit.ready.SCRIPT) as engine:
        for r,(key,_,_,_,c,room) in zip(rows[:2],cases[:2],strict=True):
            with audit.study.view(c,room):
                _,metrics,state=audit.verify(r,key,state,engine)
                if r['offer']==1:
                    assert metrics['matched']
                    with pytest.raises(AssertionError):
                        audit.verify(r,key,[],engine)
                    with pytest.raises(AssertionError):
                        audit.verify(dict(r,estimate=r['estimate']+1),key,state[:1],engine)
