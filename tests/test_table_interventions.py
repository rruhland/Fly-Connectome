import gzip
import json
import numpy as np
from scripts.continual import table_interventions_score as audit

study=audit.source


def test_target_history_is_restored():
    for slot in range(4):
        doc=json.load(gzip.open(study.PRACTICE/f'case-{slot}.json.gz'))
        for row in doc['rows']:
            baseline=study.references(row['ref'],row['u'][-1])
            for (t,j,p,s),u,reason in study.variants(row):
                if reason:
                    continue
                delta=study.references(row['ref'],u)-baseline
                expected=np.zeros_like(delta)
                expected[t+1:t+p+1,j]=s*.25*study.STEP
                np.testing.assert_allclose(delta,expected,atol=1.e-12,rtol=0)
                assert abs(u).max()<=.8


def test_matching_quadratic_and_label():
    rng=np.random.default_rng(840)
    x=rng.normal(size=(30,6))
    du=rng.uniform(-.25,.25,len(x))
    delta=audit.design(x,du)
    np.testing.assert_allclose(delta[:,0],(x[:,0]+du)**2-x[:,0]**2)
    np.testing.assert_allclose(delta[:,1:],du[:,None]*x[:,1:])
    np.testing.assert_allclose(audit.cost(np.array([3.,4.,5.,4.]),1.,1.),[2.,4.])


def test_native_comparisons():
    d=audit.report()
    saved=json.loads((study.ROOT/'results.json').read_text())
    assert saved['excluded']==d['excluded'] and d['n']==632
    assert sum(d['excluded'].values())+d['n']==70*16
    for p,v in d['periods'].items():
        assert not v['overlap'] and v['launches']==8 and not any(v['tests'].values())
        np.testing.assert_allclose(v['model']['causal'],saved['periods'][p]['model']['causal'],atol=1.e-12)
        for key,a in v['metrics'].items():
            assert a['causal']['trimmed']>0 and abs(a['causal']['correlation'])<.1
