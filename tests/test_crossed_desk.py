from hashlib import sha256
from itertools import combinations
import json
from scripts.continual import crossed_desk_score as audit

study=audit.study


def test_balanced_crosses():
    cases=[r for g in range(6) for r in study.offers(g)]
    assert len(set(r[0]['seed'] for r in cases))==24
    for flex in (True,False):
        rows=[(k['sign'],level,a) for k,level,a,j in cases if k['flex']==flex and level is not None]
        assert len(rows)==9
        for i,j in combinations(range(3),2):
            assert len({(r[i],r[j]) for r in rows})==9


def test_identical_calibration_and_frozen_response():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(v==d[k] for k,v in audit.grade(d['groups'],d['waits']).items())
    for k in study.ROLES:
        assert len(d['groups'][k])==18 and len(d['waits'][k])==6
    assert sum(r['updates'] for r in d['groups']['body'])>0
    assert sum(r['updates'] for r in d['groups']['frozen'])==0
    for g in range(6):
        records=iter(study.sim.play.read(study.path(g)))
        for k,level,angle,j in study.offers(g):
            a,b,c=(next(records) for _ in range(3))
            assert a['seed']==b['seed']==c['seed']==k['seed']
            assert b['prefix']==c['prefix'] and a['estimate']==0.
            assert b['trace'][0]['obs']==c['trace'][0]['obs']
        assert next(records,None) is None
