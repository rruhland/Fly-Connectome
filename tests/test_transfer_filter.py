import gzip
import json
import numpy as np

from scripts.continual import transfer_filter as job


def test_delay_preserves_held_angles_and_shifts_transients():
    p = np.ones(142)
    w = np.arange(1,28).reshape(3,9)
    p[39:58:9] = [1.,.75,.5]
    a = [job.response(p,w,k)[31:58].reshape(3,9) for k in job.ARMS]
    np.testing.assert_array_equal(a[1][:,0],0.)
    np.testing.assert_allclose(a[1][:,1:-1],a[0][:,:-2])
    for x in a:
        np.testing.assert_array_equal(x[:,-1],p[39:58:9])
    np.testing.assert_allclose(a[2]/a[2][:,-1,None],np.roll(w/w[:,-1,None],1,axis=0))
    assert p[31]==1.


def test_predict_before_observing():
    s = job.run.start(1)[0]
    cmd = np.ones((3,3))
    q = np.arange(9).reshape(3,3)
    updated,err = job.observe(s,q,cmd)
    fixed,ref = job.observe(s,q,cmd,False)
    np.testing.assert_array_equal(s,fixed)
    np.testing.assert_array_equal(err[0],ref[0])
    assert not np.array_equal(s,updated)
    assert not np.array_equal(err[1],ref[1])


def test_transfer_totals_and_protected_copy():
    data = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    assert data['n']==1366
    for player in job.PLAYERS:
        for arm in job.ARMS:
            rows = [r for r in data['rows'] if (r['player'],r['arm'])==(player,arm)]
            assert len(rows)==8
            assert job.summary(rows)==data['stats'][player][arm]
            for r in rows:
                assert abs(r['errors'][1]-data['initial'][1])<1.e-10
                assert len(r['events'])==6
                e = r['events'][0]
                assert e['tape'][0]==e['tape'][2]==e['tape'][-1]
