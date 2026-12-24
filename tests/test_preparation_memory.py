from hashlib import sha256
import json
from scripts.continual import preparation_memory as study


def test_selection_uses_paired_streams():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert all(sha256(study.Path(k).read_bytes()).hexdigest()==v for k,v in d['hashes'].items())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits']).items())
    assert list(study.records(range(6)))==d['assignments']
    assert len(d['assignments'])==24
    assert sum(bool(a['observed']) for a in d['assignments'])==9
    assert all(a['strong']==[0,2] for a in d['assignments'])
    assert not d['passed']


def test_fallback_and_no_early_write():
    a=list(study.records(range(6)))
    for g in range(6):
        bs=[r for r in study.sim.play.read(study.panel.path(g)) if r['role']=='body']
        obs=study.sim.play.read(study.ROOT/f'observed-{g}.json.gz')
        for j,(r,b) in enumerate(zip(obs,bs,strict=True)):
            assert r['prefix']==b['prefix'] and r['seed']==b['seed']==a[4*g+j]['seed']
            if not a[4*g+j]['observed']:
                assert r['trace']==b['trace']
            for u,v in zip(r['trace'],b['trace'],strict=True):
                if u['started']:
                    assert v['started']
                    break
                assert u==v
