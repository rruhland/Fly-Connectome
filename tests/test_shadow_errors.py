import numpy as np
from scripts.continual import shadow_errors as shadow,first_write_effect as causal


def test_observer_has_no_alternative_feedback_and_reproduces():
    stamp = shadow._read(shadow.ROOT/'results.json')
    assert all(shadow.digest(k)==v for k,v in stamp['pins'].items())
    report = shadow.report(2)
    assert report['groups']==stamp['groups']
    for g in report['groups']:
        a = g['roles']
        assert not a['frozen']['changes']
        assert set(a['wins']['writes']).isdisjoint(a['losses']['writes'])
        assert sorted(a['wins']['writes']+a['losses']['writes'])==a['online']['writes']


def test_first_divergence_uses_identical_prep_and_uncontaminated_refresh():
    r = shadow._read(causal.ROOT/'results.json')
    assert all(shadow.digest(k)==v for k,v in r['pins'].items())
    for s in r['rows']:
        assert all(len(set(h.values()))==1 for h in s['history'])
        assert s['index']==len(s['history'])
        p = s['actions']
        assert p['online']//3==p['frozen']//3
        assert p['wins']==p['frozen']!=p['losses']==p['online']
        assert min(s['ticks'])>6
        assert np.max(np.abs(s['u']))<=.8
        y = np.array(s['results'],int)
        assert s['nominal']==y[1,0]-y[0,0] and s['stable']==np.diff(y.min(1))[0]
