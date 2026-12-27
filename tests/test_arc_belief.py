import gzip
import json

import numpy as np
import pytest

from scripts.continual import arc_belief as a, arc_belief_score as replay
from scripts.continual.desk_landmarks import Mark


def prior():
    params = json.loads((replay.ROOT/'fit.json').read_bytes())['prior']
    return a.Prior(**{k:np.array(v) for k,v in params.items()})


def test_shared_update_matches_joint_gaussian():
    p = prior()
    r = a.Belief(p,'carry')
    ids = [0,1,3,7,10,11,12,13,14,15]
    y = np.random.default_rng(11).normal(size=len(ids))
    for i,v in zip(ids,y,strict=True):
        if i==12:
            r.begin()
        r.read(i%12,v)
    c = np.block([[p.total,p.shared],[p.shared,p.total]])
    bayes = c[:,ids]@np.linalg.inv(c[np.ix_(ids,ids)])
    np.testing.assert_allclose(r.mean,(bayes@y)[-12:],atol=1e-10)
    np.testing.assert_allclose(r.var,(c-bayes@c[ids])[-12:,-12:],atol=1e-10)
    assert np.linalg.eigvalsh(p.shared).min()>-1e-9
    assert np.linalg.eigvalsh(p.total-p.shared).min()>0


def test_causal_anchor_and_censored_observation():
    m = [Mark(-38,-30,8.,0.),Mark(-5,0,6.,0.),Mark(28,33,3.,.4)]
    i,x = a.anchor(m)
    assert i==2
    np.testing.assert_array_equal(a.anchor(m+[Mark(61,66,None,None)])[1],x)
    assert a.anchor([m[0],Mark(100,111,3.,1.)]) is None
    s = a.Player(prior())
    s.begin(x,3.)
    original = s.predict()
    s.read(np.full(2,np.nan))
    assert s.predict()==original
    for j in range(5):
        s.read(np.array([0.,3.]))
    with pytest.raises(ValueError):
        s.predict()
    with pytest.raises(ValueError):
        a.anchor([Mark(5,1,4.,0.)])


def test_saved_evidence():
    d = json.loads(gzip.decompress((replay.ROOT/'results.json.gz').read_bytes()))
    assert [d['stats'][n]['labeled'] for n in ('desk','even','locked','mixed','switch')]==[8,16,16,21,22]
    for name in ('desk','even','locked','mixed','switch'):
        assert replay.score(d['rows'][name])==d['stats'][name]
        for r in d['rows'][name]:
            if not r.get('target'):
                continue
            if not r['previous']:
                for s in r['decisions']:
                    np.testing.assert_allclose(s['carry'],s['reset'],atol=1e-9)
    assert d['stats']['switch']['all'][0]['early']==21


def test_protect_target_and_do_not_reset_shared_mean():
    p = prior()
    s = a.Player(p)
    s.begin(np.ones(8),3.)
    s.read(np.array([.5,2.]))
    s.read(np.array([.7,2.]))
    before = s.predict()
    z = s.states['carry'].mu.copy()
    s.begin(np.ones(8),3.)
    np.testing.assert_array_equal(s.states['carry'].mu,z)
    assert before['reset']!=s.predict()['reset']
    assert s.predict()['reset']==s.predict()['frozen']


def test_retention_audit():
    d = json.loads((replay.ROOT/'audit.json').read_bytes())
    assert sum(r['retained'] for r in d['desk'])==2
    assert [r['seed'] for r in d['desk'] if r['later']==r['at']]==[56]
    assert d['omit']['switch'][3][0]<d['omit']['switch'][3][1]
