import gzip
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from scripts.continual import drop_timing as trial, drop_timing_plot as plot


def test_free_fall_clock_and_inverse():
    p = np.zeros(142)
    p[107] = 1
    p[115:121] = [.07,-.10,.19,.1,-.06,-1.8]
    q = p.copy()
    for k in range(19):
        actual = trial.desynchronize(p,k)
        np.testing.assert_allclose(q,actual,rtol=0,atol=1e-12)
        np.testing.assert_allclose(p,trial.desynchronize(actual,-k),rtol=0,atol=1e-12)
        q[120] -= 9.81/600
        q[115:118] += q[118:121]/600
    for v in (19,-19,1.5):
        with pytest.raises(ValueError):
            trial.desynchronize(p,v)


def test_free_contact_and_stop_do_not_score():
    edge = [.05,.045,.01,.12,0.]
    ok = [.051,.045,.01,.12,0.]
    absent = [0.]*5
    assert trial.grade([ok,ok,absent],.12)==(0,'late')
    assert trial.grade([ok,edge,ok],.13)==(0,'speed')
    assert trial.grade([ok,ok,absent],.13)==(1,'absent')


def test_all_original_contacts_and_lower_envelope():
    d = json.loads(gzip.decompress((trial.ROOT/'results.json.gz').read_bytes()))
    assert len(d['rows'])==48
    for g in range(4):
        records = json.loads((trial.play.ROOT/f'check-{g}.json').read_bytes())['rows']
        for r in [a for a in d['rows'] if a['group']==g]:
            b = records[r['offer']]
            assert b['seed']==r['seed'] and b[r['mode']]['hits']==r['n'][18]
            assert r['error']<1e-7 and r['measured']<1e-8
            for j,n in enumerate(r['floor']):
                assert n==min(r['n'][18-j:19+j])
    assert d['stats']['flex']['triples'][-1]==1
    assert plot.chart()==(trial.ROOT/'timing.svg').read_text()
    ET.fromstring(plot.chart())
