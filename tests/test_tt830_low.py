import numpy as np
from scripts.experimental import tt832_low_transfer as G, tt742_refresh_code as D
from scripts.experimental.tt4_transfer_trial import _read,_hash

U,L = G.U,G.L


def test_low_sightings_and_teacher_support():
    r = _read(L.ROOT/'summary.json')
    assert r['protocol']==_hash(L.PLAN) and r['rows']==_hash(L.ROOT/'rows.json.gz')
    assert r['choice'] is None and r['held'][2]['scores']['carry']['low']==13
    low = [v for v in _read(L.ROOT/'rows.json.gz') if v['target'] is not None and v['target']<L.CUT]
    assert len(low)==47 and sum(not v['paid'] for v in low)==25
    k = np.load(D.BANK)['x'][:,10]
    x = k*[.16,.31,.12,.88,.7,1.35]+[0,-1,.95,0,-3.7,0]
    np.testing.assert_allclose(np.stack([D.L.key(v) for v in x]),k,atol=1.e-9)
    assert sum(L.view(v)[2]<L.CUT for v in x)==2


def test_late_teacher_and_independent_responses():
    s = _read(U.ROOT/'summary.json')
    assert s['advance'] and s['stats']==dict(n=19,base=12,teacher=17,save=5,loss=0)
    seen = set()
    for c in sum(_read(U.PLAN)['jobs'],[]):
        f = U.path(c)
        assert _hash(f)==s['files'][c['idx']]
        r = _read(f)
        assert r['case']==c and r['protocol']==_hash(U.PLAN)
        assert r['replay']['commands']==U.digest_json(r['tape'])
        assert L.view(r['history'][24]['x'])[2]<L.CUT
        seen.add(c['origin'])
    summary = _read(G.ROOT/'summary.json')
    assert summary['choice'] is None and summary['pooled']['legal']==[3,4,4]
    for name,h in summary['files'].items():
        f = G.ROOT/name
        assert _hash(f)==h
        z = _read(f)
        assert z['source']['file'] not in seen and z['protocol']==_hash(G.PLAN)
        assert all(v['replayed'] for r in z['rows'] for v in r['results'])
