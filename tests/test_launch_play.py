"""Causality, geometric calibration and empty return checks for CL1179–83."""
from copy import deepcopy
import gzip
import json
import numpy as np
import pytest

from scripts.continual import launch_update as timing,launch_play_score as launch
from scripts.continual import ready_span as ready,ready_span_score as span
from scripts.continual import grip_range as fit,range_play as player


def sample(module,group=0):
    with gzip.open(module.path(group)) as f:
        return json.load(f)[0]


def test_tail_excludes_current_and_future_writes():
    r = sample(launch.run)
    cue = timing.observe(r['trace'])
    assert cue and launch.revisions(r)>0
    i = next(i for i,t in enumerate(r['trace']) if t['i']==cue['i'])
    restricted = deepcopy(r['trace'][:i+1])
    restricted[-1]['issued'] = None
    assert timing.observe(restricted)==cue
    assert timing.observe(restricted[:-1]) is None
    restricted[-1]['readout']['revision']['v'] += .001
    with pytest.raises(AssertionError):
        launch.revisions(dict(r,trace=restricted))


def test_no_motion_term_on_still_history():
    trace = sample(launch.run)['trace']
    cue = timing.observe(trace)
    for t in trace:
        t['encoder'] = [.4,-.5,.2]
        t['issued'] = [0.,.5,-1.,1.,0.]
    a = timing.observe(trace)
    assert a['i']==cue['i'] and a['v']==dict(rigid=0.,tool=0.)
    assert a['forecast']['updated']==a['forecast']['tool']==a['forecast']['reverse']


def test_original_geometry_and_public_calibration():
    r = sample(ready,1)
    x = r['x']
    poses = fit.poses(x['q'])
    a,b = fit.practice(poses,4,n=64)
    u,v = fit.prior.synthesize(poses,n=64)
    np.testing.assert_array_equal(a,u)
    np.testing.assert_array_equal(b,v)
    assert r['estimate']==-3.
    result = fit.predict(x['views'],poses)
    assert result['original']==r['estimate']
    angle = player.infer(x['views'],x['q'],'learn')['estimate']
    assert -8<=angle<-3 and angle==pytest.approx(result['extended'])
    assert fit.residual(-7.,-8.)==pytest.approx(7-54*fit.STEP)


def test_missing_setup_views_have_no_moving_estimate():
    x = sample(ready)['x']
    x['views'][1] = []
    assert player.infer(x['views'],x['q'],'learn')==dict(estimate=0.)
    assert fit.predict(x['views'],fit.poses(x['q']))['extended']==0.


def test_both_stages_keep_receipt_continuity():
    r = sample(ready,1)
    prefix = r['prefix']
    assert prefix['prep'][29]['issued']!=prefix['origin']
    span.check(r,dict(trace=r['idle']))
    prefix['prep'][30]['issued'][2] += fit.STEP
    with pytest.raises(AssertionError):
        span.check(r,dict(trace=r['idle']))


def test_added_second_preserves_all_physical_intervals():
    class Scene:
        def __init__(self):
            self.times = [-2.,-1.5]
            self.received = []
        def advance(self,i,steps):
            assert self.times[-1]==pytest.approx(i/30)
            self.received.append(steps)
            self.times.append((i+1)/30)
    w = Scene()
    ready.advance(w,[dict(steps=i) for i in range(30)])
    assert w.times[:2]==[-3.,-2.5] and w.times[-1]==-1.5
    assert w.received==list(range(30))


def test_extended_estimate_uses_the_actual_camera_history():
    previous = sample(ready)
    current = sample(player)
    assert current['x']==previous['x']
    x = previous['x']
    old = sample(ready.panel.panel)
    assert old['x']['views']!=x['views']
    correct = player.infer(x['views'],x['q'],'learn')['estimate']
    assert current['estimate']==pytest.approx(correct)
    assert previous['estimate']==3. and correct>3.
    assert abs(current['estimate']-player.infer(old['x']['views'],old['x']['q'],'learn')['estimate'])>.01
    assert max(map(abs,current['prefix']['origin']))<=18*fit.STEP
