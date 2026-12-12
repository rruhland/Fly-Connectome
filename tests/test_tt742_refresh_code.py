import numpy as np
from scripts.experimental import tt742_refresh_code as S


def test_full_refresh_obeys_its_public_information_clock():
    p = S.Policy()
    h = S._read(S.Q.C.path(0))['history'][14:25]
    a = p.build(h)
    for i in (1,5,8,10):
        b = p.build(h[:i]+h[:11-i])
        np.testing.assert_array_equal(a[:,:i],b[:,:i])
        np.testing.assert_array_equal(a[0],b[0])
        assert not np.array_equal(a[2,i],b[2,i])


def test_full_code_and_cue_prediction_match_the_source():
    p = S.Policy()
    h = S._read(S.Q.C.path(0))['history'][14:25]
    data = p.build(h)
    pred = S._read(S.Q.path(0))['pred']
    np.testing.assert_allclose(data[0],S.Q.decode(np.array(pred))[0],rtol=0,atol=1.e-11)
    a = S.M.F.Policy()
    d = a.opt.predict(S.L.key(h[10]['x']))[-50:].reshape(10,5)
    np.testing.assert_allclose(data[3,10:],d,rtol=0,atol=1.e-11)
