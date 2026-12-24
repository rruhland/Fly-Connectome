from hashlib import sha256
import json
import numpy as np
from scripts.continual import body_level_score as audit

study=audit.study


def test_static_offset_is_not_a_response():
    q=np.array([[0,0,.24,0,0],[0,0,.20,0,0],[0,0,.46,0,0]])
    v={'trace':[dict(i=i-1,measured=x) for i,x in enumerate(q)]}
    assert audit.measured_motion(v)==1/30


def test_public_preparation_and_receipts():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(p).read_bytes()).hexdigest()==digest for p,digest in d['hashes'].items())
    assert all(d[k]==v for k,v in audit.grade(d['groups'],d['waits']).items())
    obs=json.loads((study.ROOT/'observations.json').read_text())
    assert obs['sha256']==sha256((study.image.ROOT/'results.json').read_bytes()).hexdigest()
    assert d['passed'] and d['effects']['learn']['pair_wins']==3
    for g in range(4):
        rows=study.sim.play.read(study.path(g))
        for r,(key,level,angle,j,role,value) in zip(rows,study.cases(g),strict=True):
            assert r['estimate']==value and r['seed']==key['seed'] and r['role']==role
            tick=audit.audit.TICK
            command=tick*np.clip(np.floor(-value/3/tick+.5),-11,11)
            assert r['prefix']['origin']==[0,command,command,command,0]
            t=audit.measured_motion(r)
            assert t is None or t>=0
            if level is None:
                assert all(not v['started'] and v['issued']==r['prefix']['origin'] for v in r['trace'])
