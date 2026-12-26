import json

import cv2
import numpy as np
import pytest

from scripts.continual import bracket_clock as study,bracket_play as prep,lens_memory as memory


def test_detector_needs_one_candidate_and_a_paddle():
    im = np.full((480,640,3),142,dtype=np.uint8)
    face = (315,305,75)
    assert study.view.detect(im,face) is None
    im[285:305,125:145] = 40
    assert study.view.detect(im,None) is None
    assert study.view.detect(im,face)==pytest.approx((134.5,294.5))
    im[285:305,475:495] = 40
    assert study.view.detect(im,face) is None
    for i in range(4):
        im = cv2.imread(str(study.ROOT/f'view-{i}.jpg'))
        blade,lens = study.read(im)
        assert lens and blade and lens[0]<blade[0]


def test_no_motion_or_no_observation_preserves_prior():
    frames = [[t/30,[300,310,75],[105,245]] for t in range(60)]
    result = prep.calibrate([[0]*5]*60,frames,47)
    assert result['ms']==47 and not result['used']
    with pytest.raises(ValueError):
        prep.calibrate([[0]*5]*30,frames,47)
    assert memory.update(47,None)==47
    assert memory.update(47,dict(ms=34,correlation=.92))==47
    assert memory.update(47,dict(ms=34,correlation=.99))==34


def test_clock_fit_known_delay_under_partial_loss():
    # Joint angles below are pitch-only, in degrees.
    def q(t):
        return 2*np.sin(15*t)
    ticks = [[i/30,[q(i/30)]*3,True] for i in range(31)]
    arm = np.sum(study.audit.replay.motion.LEVER+np.radians(152))
    frames = [[t,t+.01,[300,300,75],None if i%3==1 else [150,float(255-arm*q(t-.056))]]
              for i in range(28) for t in [.08+i*.032]]
    result = memory.estimate(ticks,frames)
    assert abs(result['ms']-56)<=2
    assert memory.estimate(ticks,[]) is None
    assert memory.estimate([[t,v,False] for t,v,_ in ticks],frames) is None


def test_preparation_updates_and_fallback():
    rows = prep.play.sim.play.read(prep.path(1))
    for r in rows:
        q = [s['encoder'] for s in r['prefix']['prep']]
        assert prep.calibrate(q,r['prep_frames'],r['startup_ms'])==r['bracket']
        assert prep.calibrate(q,[],r['startup_ms'])['ms']==r['startup_ms']
    assert any(r['delay_ms']!=r['startup_ms'] for r in rows)
    report = json.loads((study.ROOT/'results.json').read_text())
    assert all(not any(r['negatives']) for r in report['rows'])


def test_new_delay_cannot_change_the_drop_that_taught_it():
    online = prep.play.sim.play.read(memory.path(0))
    startup = prep.play.sim.play.read(memory.path(4))
    assert online[0]['trace']==startup[0]['trace']
    ms = online[0]['startup_ms']
    for r,b in zip(online,startup,strict=True):
        assert r['delay_ms']==ms and b['delay_ms']==r['startup_ms']
        ticks = [(t['obs']['now'],t['encoder'],t['started']) for t in r['trace']]
        ms = memory.update(ms,memory.estimate(ticks,r['lens_frames']))
    assert any(r['delay_ms']!=b['delay_ms'] for r,b in zip(online,startup,strict=True))
