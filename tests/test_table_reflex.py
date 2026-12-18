import numpy as np
from scripts.continual.table_reflex import Player, DATA, fit


def test_no_departure_or_contact_label_required():
    with np.load(DATA) as data:
        public = {k:data[k] for k in ('a','won','incoming','n','velocity')}
    drive, tilt = fit(public, 'wins')[:, 0]
    fixed, permuted = fit(public, 'shuffle')[:, 0]
    assert drive == fixed and drive > 0
    assert tilt < 0 and tilt != permuted


def test_tool_axis_and_transverse_channels():
    p = Player.__new__(Player)
    p.axis = np.array([0.,0.,1.])
    p.update((3, None, np.array([.3,-.4,-1.])))
    np.testing.assert_array_equal(p.cue[0,:2], [.3,-.4])
    np.testing.assert_allclose(p.cue[0]@p.axis, np.sqrt(1.25))


def test_surface_loss_is_invariant_to_common_motion():
    from scripts.continual.surface_loss import relative, loss
    with np.load(DATA) as data:
        sample = {k:data[k] for k in ('a','incoming','velocity','n','target')}
    v, w = relative(sample)
    for k in ('incoming','velocity','target'):
        sample[k] += [1.,.5,-2.]
    a, b = relative(sample)
    np.testing.assert_allclose([a,b], [v,w])
    assert abs(loss(a,b)-loss(v,w)) < 1e-12
