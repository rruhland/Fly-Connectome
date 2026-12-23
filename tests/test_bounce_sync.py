"""Offline tests. No camera, controller or arm access."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.capacity_audit import capability as report
from scripts.bouncing.capacity_score import capability
from scripts.bouncing.console import motion_text
from scripts.bouncing.load_score import LOADS
from scripts.continual.bounce_dose import taper
from scripts.continual.bounce_sync import align,registration
from scripts.continual.bounce_windup import unwind


def paths(lag=.048):
    t = np.arange(-7,27)/30
    z = 17*(1-np.cos(np.maximum(0.,t)*15))
    s = np.arange(-3,17)/20
    y = 5+1.1*np.interp(s-lag,t,z)
    return t,z,s,y


@pytest.mark.parametrize("lag",[.020,.048,.080])
def test_alignment_recovers_independent_clocks_and_scale(lag):
    t,z,s,y = paths(lag)
    y[8] += 36.
    before = y.copy()
    fit = align(t,z,s,y)
    assert fit["delay_ms"]==pytest.approx(1000*lag,abs=4)
    assert fit["scale"]==pytest.approx(1.1,abs=.03)
    assert fit["frames"]==16
    np.testing.assert_array_equal(y,before)


def test_insufficient_evidence_stays_unknown():
    t,z,s,y = paths()
    assert align(t,z*0,s,y) is None
    assert align(t,z,s,y*0) is None
    assert align(t,z,s[:9],y[:9]) is None
    assert align(t,z,s,-y) is None
    assert align(t,z,s,y[::-1]) is None
    assert align(np.delete(t,9),np.delete(z,9),s,y) is None
    assert align(*paths(.0)) is None
    assert align(t,np.maximum(0.,t)*55,s,np.maximum(0.,s-.04)*55) is None
    with pytest.raises(ValueError):
        align(t,z,s[::-1],y)


def test_report_uses_encoder_measurements_only_and_preserves_missing_frames():
    class Arm:
        @staticmethod
        def pose(q):
            return np.column_stack((q[:,:2],q[:,3]*.1))
    t,z,s,y = paths()
    log = [dict(sampled=2+u,q=[0,0,0,h/100,0]) for u,h in zip(t,z)]
    samples = [dict(stamp=2+u) for u in s]
    marks = [[[340,320-h],None,None] for h in y]
    marks[9][0] = None
    fit = registration(samples,marks,2.,[340,320,76],log[:-1],log[-1],Arm())
    assert fit["frames"]==15 and abs(fit["delay_ms"]-48)<=2
    assert registration(samples,marks,None,[340,320,76],log,None,Arm()) is None
    base = dict(estimated_lift_mm=16,span_ms=500,estimated_up_mm_s=182,target_deg=[1]*5,
                travel_deg=[1]*5,response_ms=[None]*5)
    assert "Image lag" not in motion_text(base)[0]
    title = motion_text(dict(base,image_sync=fit))[0]
    assert f"Image lag ≈ {fit['delay_ms']} ms" in title and "182 mm/s" in title


def test_capability_changes_only_the_simulated_drive():
    body = LOADS["wrist"]
    assert capability(body,"base") is body
    faster = capability(body,"rate")
    assert faster.speeds[1:4]==(0,0,22) and faster.lowering==(0,62,22)
    assert faster.acceleration==body.acceleration
    assert capability(body,"accel").down_acceleration==2*body.down_acceleration
    assert capability(body,"lag").lag==body.lag/2
    assert capability(body,"lag").delay==body.delay
    full = capability(body,"full")
    assert full.speeds[1:4]==full.lowering==(70,70,70)
    assert full.acceleration==full.down_acceleration==1400
    assert body.speeds[1:4]==(0,0,11)
    with pytest.raises(ValueError):
        capability(body,"unknown")


def test_compare_only_matching_drive_draws():
    def panel(study,first,up):
        hit = dict(active=True,rise=80,speed=.1 if up else 0.)
        r = dict(hits=[hit,hit],trigger=True,settled=True)
        return dict(study=study,first=first,cases=dict(load=dict(first=first,rows=[dict(relative=r)])))
    base = panel("base",1,False)
    result = report([base,panel("rate",1,True)])
    assert result["rate"]["gains"]==1 and result["rate"]["losses"]==0
    with pytest.raises(ValueError):
        report([base,panel("rate",2,True)])
    with pytest.raises(ValueError):
        report([base,base])


def test_offline_pitch_corrections_are_limited_to_pitch():
    player = SimpleNamespace(ref=np.array([.12,-.3,.25,.1,.2]),lo=np.full(5,-1.),hi=np.ones(5))
    bus = SimpleNamespace(sent=np.zeros(5))
    unwind(player,bus,np.ones(5),np.ones(5),"limit")
    np.testing.assert_allclose(player.ref,[.12,0.,0.,0.,.2])
    np.testing.assert_allclose(bus.sent,0.)
    body = SimpleNamespace(measured=np.array([-2.,-2.,-1.]),home=np.zeros(5))
    action = np.array([-.25,-.6,.5,-.45,.7])
    for mode in ("measured","early","late","axis","target","stop","fixed"):
        result = taper(body,np.zeros(5),action,mode)
        assert np.all(result[[0,2,4]]==action[[0,2,4]])
        assert np.all(result[[1,3]]<=0.) and np.all(result[[1,3]]>=action[[1,3]])
