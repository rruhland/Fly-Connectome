import numpy as np

from scripts.experimental import tt702_yaw_relabel as M


def test_yaw_shift_preserves_drive_minus_feedback():
    rng = np.random.default_rng(702)
    x = rng.normal(size=(2,6))
    gain = rng.normal(size=(5,15))
    drive = rng.normal(size=(2,10,5))
    s = rng.normal(size=(2,10,15))
    cal = dict(pivot=[0.,-1.,0.],radians_per_encoder_rad=-.97)
    k,g,y = M.augment(x,np.zeros((2,2)),drive,gain,cal)
    np.testing.assert_allclose(k[:,0]*M.L.SCALE+M.L.CENTER,x)
    for i,angle in enumerate(M.ANGLES):
        moved = s.copy()
        moved[:,:,0] += angle/cal["radians_per_encoder_rad"]
        np.testing.assert_allclose(y[:,i]-moved@gain.T,drive-s@gain.T,atol=1.e-12)
        np.testing.assert_allclose(g[:,i]*M.WIDTH,-np.sin(angle))


def test_distinct_sources_and_omit_missing():
    k = np.ones((100,5,7))
    k[0] = np.nan
    k[1,4] = 0.
    a,b,d = M.nearest(k,np.zeros(7))
    assert len(set(a))==80 and 0 not in a
    assert (a[0],b[0],d)==(1,4,0.)


def test_outgoing_label_stops_at_reversal():
    rows = [{"x":[x,1.,0.,0.,v,0.]} for x,v in [(.1,3.),(.2,3.),(0.,-3.),(.4,3.)]]
    assert M.attained(rows,0)==[.2,1.]
