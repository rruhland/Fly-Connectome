"""CL1815. Separate explanatory comparisons from possible earlier experiences."""
from pathlib import Path

import numpy as np

from scripts.continual import message_cross as study


def test_strictly_earlier_eligible_and_reset():
    rows = [dict(setup=i//3,error=np.ones(4),key=np.full(6,i)) for i in range(8)]
    rows[1]['error'][:] = 0
    assert study.earlier(2,rows)==dict(near=0,last=0,known=0)
    assert study.earlier(3,rows)==dict(near=2,last=2,known=None)
    assert study.earlier(6,rows)==dict.fromkeys(['near','last','known'])
    ids,a = study.contrast(6,rows,np.ones(4))
    assert not np.array(list(a.values())).any()


def test_control_reconstitution():
    rows = [dict(setup=1,error=np.arange(4),key=np.full(6,i)) for i in range(2)]
    _,a = study.contrast(1,rows,np.ones(4))
    for role in ('near','known'):
        for j,name in enumerate(study.CHANNELS):
            np.testing.assert_array_equal(a[role+'_only_'+name]+a[role+'_omit_'+name],a[role])
            assert np.count_nonzero(a[role+'_only_'+name])<=1
        np.testing.assert_array_equal(-a[role+'_flip'],a[role])


def test_matches_cross_against_actual_sources():
    result = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,result['pins'])))==result['pins']
    data = result['data']
    assert len(data)==48
    assert np.shape([r['matrix'] for r in data])==(48,48,5)
    assert sum(result['cross'][k]['sources'] for k in ('self','same','material','range','other'))==48*48
    assert sum(result['cross'][k]['sources'] for k in ('fail','single','multiple'))==48*47
    for i,r in enumerate(data):
        for k,j in r['ids'].items():
            if j is None:
                assert r['policy'][k]==r['policy']['reset']
            else:
                assert j//6==i//6 and j<i and r['matrix'][j]==r['policy'][k]
    d = study.pair.read(study.base.ROOT/'results.json.gz')
    assert result['contrasts']['reset']['powers']==d['stats']['all']['active']['n']
