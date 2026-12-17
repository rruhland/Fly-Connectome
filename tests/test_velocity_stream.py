import numpy as np
from scripts.continual import velocity_stream_score as score
from scripts.continual import velocity_stream as s


def test_sensor_history_and_immediate_revision():
    p = np.array([[i/60,0.,0.,1.1,0.,0.] for i in range(11)])
    log,a = s.history(s.START,p)
    assert abs(log[0,0])<1.e-14
    assert np.allclose(np.exp(log[-1,:2]),1/1.1,atol=.003)
    assert abs(np.exp(log[1,1])*1.1-1)<.01
    np.testing.assert_array_equal(log[:5],s.history(s.START,p[:5])[0])
    assert s.step(a,s.measure(None,p[0])) is a
    np.testing.assert_allclose(s.history(a,p)[0][0,0],log[-1,0])


def test_causal_reaggregation():
    d = score._read(score.ROOT/'results.json')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    assert d['decision']==score.assess(d['groups'])
    for panel,g in enumerate(d['groups']):
        rows = []
        for slot in (2*panel,2*panel+1):
            data = score._read(score.ROOT/f'case-{slot}.json.gz')
            assert all(score.digest(k)==v for k,v in data['pins'].items())
            rows.extend(data['rows'])
        rows.sort(key=lambda r:(r['i'],r['leg']))
        assert g['all']==score.stats(rows)
        assert g['ordinary']==score.stats([r for r in rows if r['factor']==1.])
        assert g['changed']==score.stats([r for r in rows if r['factor']!=1.])
        assert all(v['tick']>10 for r in rows for v in r['outcomes'] if v['hit'])
        for r in rows:
            u = np.asarray(r['u'])
            np.testing.assert_array_equal(u[2,0],u[4,0])
            np.testing.assert_array_equal(u[3,0],u[5,0])
