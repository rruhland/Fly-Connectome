import gzip
import json

import numpy as np

from scripts.continual import history_transplant as trial


def test_donors_have_independent_covariances_and_lifetime():
    past = np.arange(2400.).reshape(4,600)
    new = trial.memories(past)
    np.testing.assert_array_equal(new[:4],past[[0,2,1,3]])
    trial.span.swap(new[4])
    np.testing.assert_array_equal(new[4],past[0])
    np.testing.assert_array_equal(new[5],trial.run.start(1)[0])
    new[:] = -99
    assert past.min()==0


def test_recovered_values_coincide_with_coupled_tree():
    d = json.loads(gzip.decompress((trial.ROOT/'results.json.gz').read_bytes()))
    assert trial.summary(d['rows'])==d['stats']
    previous = {r['seed']:r for g in range(4) for r in
                json.loads((trial.active.ROOT/f'check-{g}.json').read_bytes())['rows']}
    for r in d['rows']:
        assert r['hits'][0]==previous[r['seed']]['tree']['hits']
        for k in ('hits','lo','hi','floor'):
            assert r[k][0]==r[k][8] and r[k][7]==r[k][-1]
        if r['offer']==0:
            assert not any(r['changed'][i] for i in (1,2,3,5))
        assert np.all(np.array(r['lo'])>=r['hits'])
        assert np.all(np.array(r['hits'])>=r['hi'])
        assert np.all(np.array(r['hits'])>=r['floor'])


def test_only_prior_offers_can_affect_transplanted_state():
    d = json.loads(gzip.decompress((trial.ROOT/'results.json.gz').read_bytes()))
    rows = {(r['offer'],r['group']):r for r in d['rows']}
    assert len(rows)==24
    for (j,g),r in rows.items():
        assert r['body']==[rows[j,g^i]['body'][0] for i in range(4)]
        if j==0:
            np.testing.assert_array_equal(r['body'][0],trial.probe.body(trial.run.start(1)[0]))
