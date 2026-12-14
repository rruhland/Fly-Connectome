import numpy as np
from scripts.continual import mount_report as m


def test_unreachable_samples_remain_missing():
    orig = np.array([np.nan, .2, .3, np.nan])
    new = np.array([.1, np.nan, .4, np.nan])
    r = m.compare(orig,new)
    assert r['count']==2 and r['common']==1
    assert r['added']==[0] and r['lost']==[1]
    assert r['witness_ticks']==[6.,None,24.,None]
    np.testing.assert_allclose(r['median_delta_ticks'],6.)


def test_reproduction_and_preserved_standard():
    d = m.report()
    assert d==m.read(m.ROOT/'results.json')
    assert [d['panels']['early']['standard'][mth]['count'] for mth in m.FIELDS]==[14,14,11,9,4]
    assert d['panels']['later']['physical']['paired']['total']==3
