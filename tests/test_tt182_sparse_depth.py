import numpy as np

from scripts.experimental.tt182_sparse_depth import orange
from scripts.experimental.tt29_fast_camera import native_ball_pixels


def test_global_union_support_is_exact_under_arbitrary_native_depth_ties_and_distractors():
    rng=np.random.default_rng(182)
    foreground=rng.integers(0,256,(40,50,3),dtype=np.uint8)
    background=rng.integers(0,256,foreground.shape,dtype=np.uint8)
    foreground[5:9,4:8]=[241,121,10];background[15:21,40:45]=[239,126,8]
    z=rng.integers(0,3,(40,50));back=rng.integers(0,3,z.shape)
    full=np.where((z>back)[...,None],foreground,background)
    support=orange(foreground)|orange(background)
    partial=np.where(support[...,None],full,0).astype(np.uint8)
    assert np.array_equal(orange(full),orange(partial))
    for near in (None,[0.,0.],[49.,39.],[30.,9.]):
        a=native_ball_pixels(full,near);b=native_ball_pixels(partial,near)
        assert np.array_equal(a.center,b.center)
        assert (a.radius,a.clipped,a.area)==(b.radius,b.clipped,b.area)


def test_nonorange_rgb_can_be_omitted_only_from_detector_channel():
    r=np.zeros((12,16,3),np.uint8);r[...,2]=123
    assert native_ball_pixels(r) is None
    assert not orange(r).any()
    assert not np.array_equal(r,np.zeros_like(r))
