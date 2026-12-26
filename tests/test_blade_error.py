import numpy as np

from scripts.continual import blade_error as model, blade_error_score as score


def test_clock_applies_to_both_boundaries():
    early = {'obs': [None]*5}
    point = {'obs': [None]*12}
    game = {'points':[early,point], 'requests':[{'recovery':7},{'tick':15}]}
    assert score.local_times(game)==(5,6,10)


def test_no_interpolation_across_missing_packets():
    ball = np.array([[.1,.126,0.],[.1,-.074,0.]])
    center = np.zeros((2,3))
    normal = np.array([[0.,1.,0.]]*2)
    assert model.crossing(ball,center,normal,[0,2]) is None
    measured = model.crossing(ball,center,normal,[2,3])
    np.testing.assert_allclose([measured['read'],measured['mm']],[2.5,100.])


def test_decomposition_and_recorded_timing():
    result = score.archive.read(model.ROOT/'results.json')
    for name,pin in result['pins'].items():
        assert score.archive.digest(name)==pin
    assert result['summary']['corrected']==[12507]
    index = {r['id']:r for r in result['rows']}
    assert index[12507]['timing']==dict(offset=36,tick=163,lead=9,gain=0)
    assert index[7278]['timing']['lead']==2 and index[13492]['timing']['lead']==21
    assert len(index)==24
    assert {r['id'] for r in index.values() if r['flag']}=={12507,7278,13492}
    for r in index.values():
        seen = r['seen']
        np.testing.assert_allclose(sum(seen['along_mm']),seen['mm'])
        np.testing.assert_allclose(np.sum(seen['vector_mm'],axis=0),1000*np.array(seen['vector']))
