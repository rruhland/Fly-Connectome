import gzip
import json
import numpy as np
import pytest

from scripts.continual import recoil_risk as r, recoil_risk_score as s


def test_settle_only_after_next_read():
    a = r.Memory()
    a.start('desk',False)
    assert not a.read([1.,3.,0.])
    a.forecast([0.,0.,0.])
    assert not a.read([-1.,2.,0.])
    a.forecast([0.,0.,0.])
    assert a.pooled.rate==[0,0]
    with pytest.raises(ValueError):
        a.forecast([2.,0.,0.])
    row, = a.read([1.,2.,0.])
    assert row['n']==0 and row['event']==1 and row['held']
    assert row['p']['pooled']==.5 and a.pooled.rate==[0,1]
    assert a.fixed['desk'].rate==[0,0]
    a.start('table',False)
    assert not a.read([-5.,0.,-7.])
    assert a.bank['desk'].rate==[0,1] and a.reset.rate==[0,0]


def test_opposed_and_quiet():
    values = list(r.observations(np.array([-2.,0.,3.]),[0,0,0],[0,0,0]))
    assert len(values)==2 and [x[2][1] for x in values]==[1,1]
    assert [x[2][0] for x in values]==[0,5]
    with pytest.raises(ValueError):
        list(r.observations([2,np.inf,1],[0,0,0],[0,0,0]))


def test_metric_ties_grouped():
    x = s.metrics([1,0,0],[.5,.5,.25])
    assert x['tp']==1 and x['fp']==1 and x['ap']==.5
    assert x['brier']==pytest.approx(.1875)
    assert s.metrics([0,0],[0,0])['ap'] is None


def test_registered_panel():
    d = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    assert s.summary(d['rows'])==d['stats']
    h = d['stats']['desk']
    assert (h['late']['n'],h['late']['events'],h['held']['events'])==(181,6,3)
    assert h['late']['pooled']['fp']==25
    assert h['late']['local']['tp']==2 and not any(h['passes'].values())
    assert not any(h['transfer'].values())
    assert d['stats']['table']['transfer']['pooled']
