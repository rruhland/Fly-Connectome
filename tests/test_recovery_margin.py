import json
from scripts.continual import recovery_margin as study


def test_all_clocks_and_counts():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert d['scores']=={k:study.summarize(v) for k,v in d['groups'].items()}
    assert len(d['groups']['plain'])==24
    assert len({r['seed'] for r in d['groups']['plain']})==24
    for rows in d['groups'].values():
        for r in rows:
            if r['reason']!='inactive':
                continue
            ordered=[r[k] for k in study.CLOCKS if r[k]]
            assert all(a['lead']>=b['lead'] and a['bound']+1.e-6>=b['bound']
                       for a,b in zip(ordered,ordered[1:]))
            for t in ordered:
                assert t['lead']>0 and t['best']+1.e-6>=t['bound']>=r['actual']-1.e-6
                assert t['within']==(t['bound']>=r['needed'])


def test_reissue_fresh_failure():
    k,r,level=next(study.sources())
    d=json.loads((study.ROOT/'results.json').read_text())
    with study.sim.play.engine('settling_cross') as engine:
        w=study.world(r,level,engine)
        assert study.measure(r,w)==d['groups'][k][0]
