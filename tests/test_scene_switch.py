from hashlib import sha256
import json
from scripts.continual import scene_switch_score as audit


def test_continual_selection_and_negative_replication():
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert all(v==d[k] for k,v in audit.grade(d['groups'],d['waits']).items())
    assert not d['success'] and not d['revision']
    assert d['later']['effects']['reset']['net']==5
    assert d['later']['effects']['reset']['triple']==0
    assert all(len(w)==4 and not any(v['wrote'] or v['allowed'] for v in w) for w in d['waits'].values())
    for g in range(4):
        p=audit.study.path(g)
        assert sha256(p.read_bytes()).hexdigest()==d['hashes'][str(p)]
        rooms=[c[5] for c in audit.study.cases(g) if c[3] is not None]
        assert len(set(rooms))==2 and rooms[:2]*4==rooms


def test_reuse_only_identical_timing():
    for g in range(4):
        rows=iter(audit.sim.play.read(audit.study.path(g)))
        for *_,pattern in audit.study.cases(g):
            uses=[next(rows) for _ in audit.study.ROLES]
            trials=next(rows)
            assert len(set(u['trial'] for u in uses))==len(trials)
            assigned={}
            for u in uses:
                _,timing=audit.study.simulation(None,u['role'],pattern)
                assert assigned.setdefault(u['trial'],timing)==timing
        assert next(rows,None) is None
