import numpy as np

from scripts.continual import stereo_body as s


def test_red_support_and_edge():
    img = np.zeros((40,40,3),np.uint8)
    img[6:16,8:18] = (180,41,20)
    img[17:30,18:36] = (180,180,10)
    np.testing.assert_allclose(s.dot(s.cam.red(img)),[12.5,10.5])
    img[:10,8:18] = (180,41,20)
    assert s.dot(s.cam.red(img)) is None


def test_calibration_with_known_transform():
    p = np.random.default_rng(127).uniform(-.3,.3,(80,3))
    mats = np.array([np.c_[np.eye(3),[x,.2,1.8]] for x in (-.6,.6)])
    uv = np.array([s.project(p,m) for m in mats])
    fit = np.stack([s.calibrate(p,u) for u in uv])
    np.testing.assert_allclose(fit,mats,atol=1.e-7)
    np.testing.assert_allclose(s.locate(uv[:,5],fit),p[5],atol=1.e-7)
    uv[1,5,1] += .1
    assert s.locate(uv[:,5],fit) is None
    uv[1,5,1] = np.nan
    assert s.locate(uv[:,5],fit) is None


def test_no_current_or_later_image_used():
    ids = [(i,0,t) for i in range(3) for t in range(6)]
    obs = np.random.default_rng(39).normal(size=(len(ids),3))
    orig = s.register(ids,obs)
    for k in range(len(ids)):
        alt = obs.copy()
        alt[k:] += 10.
        np.testing.assert_array_equal(s.register(ids,alt)[:k+1],orig[:k+1])
    np.testing.assert_array_equal(orig[6::6,4],0.)
    np.testing.assert_allclose(orig[6:,2],np.repeat([np.median(obs[:6],axis=0)],12,axis=0))
    np.testing.assert_array_equal(orig[:,5],0.)


def test_image_receipts():
    for k in ('prior','test'):
        meta,records = s.load(k)
        for frame,t in zip(records['rgb'],[0,72,88],strict=True):
            assert s.cam.sha256(frame.tobytes()).hexdigest()==meta['hashes'][t//8]
            np.testing.assert_array_equal(s.cam.red(frame),np.unpackbits(records['red'][t//8],axis=-1))


def test_full_stereo_result():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['useful'] and not d['continuing']
