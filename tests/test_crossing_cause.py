from pathlib import Path

import numpy as np

from scripts.continual import signed_response_archive as archive


ROOT = Path('artifacts/cl1559_crossing_cause')


def test_all_branches_and_first_disagreement():
    raw = archive.read(ROOT/'trials.json.gz')
    assert all(archive.digest(k)==v for k,v in raw['pins'].items())
    assert len(raw['rows'])==31 and sum(r['first'] for r in raw['rows'])==7
    for r in raw['rows']:
        assert [t['dz'] for t in r['trials']]==[0.,-.001,.001]
        k = round(60*r['key'][2])-12
        for t in r['trials']:
            u = np.array(t['rates'])
            assert len(u)==(4 if r['first'] else 2)
            assert np.all(u[:,:4]==u[:1,:4])
            np.testing.assert_array_equal(u[::2,:k],u[1::2,:k])
            if r['first'] and not t['dz']:
                first = np.flatnonzero(np.any(u[1]!=u[2],axis=1))[0]
                assert first==r['relative']


def test_gain_is_not_the_same_as_the_edit():
    data = archive.read(ROOT/'results.json')
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    origin = data['origin']
    assert origin['changed']==[2] and origin['records']==10
    np.testing.assert_allclose(origin['applied'],[1.007652695,.6111985646])
    eighth = next(r for r in data['report']['detail'] if r['id']==5203)
    assert eighth['read']==4 and eighth['leg']==7
    assert eighth['legal']==[[False]*3,[False]*3,[True]*3,[True,False,True]]
    assert data['report']['trials']==228
