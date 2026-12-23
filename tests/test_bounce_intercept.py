import numpy as np
import pytest

from scripts.bouncing.console import motion_text
from scripts.continual.bounce_effort import opening_gain
from scripts.continual.bounce_intercept import crossing


class Arm:
    @staticmethod
    def pose(q):
        return np.column_stack((q[:,:2],q[:,3]))


def example():
    # Held until activation, then 100 mm/s of measured motion.
    rows = [dict(sampled=i*.033,q=[0.,0.,0.,max(0.,i)*.0033,0.]) for i in range(-4,7)]
    return dict(approach=dict(fall_ms=139,period_ms=40),sync=dict(delay_ms=40),
                active=0.,rows=rows,terminal=None,arm=Arm())


def test_first_crossing_uses_only_measured_pose_and_available_clocks():
    args = example()
    estimate = crossing(**args)
    assert estimate==dict(delay_source="blade",crossing_ms=99,variation_ms=15,
                          speed_mm_s=100,range_mm_s=[100,100],lift_mm=9.9,lift_range_mm=[8.4,11.4])
    args["sync"] = None
    estimate = crossing(**args)
    assert estimate["delay_source"]=="period" and estimate["crossing_ms"]==89
    assert estimate["lift_mm"]==8.9 and estimate["lift_range_mm"]==[5.9,11.9]
    report = dict(estimated_lift_mm=15.,estimated_up_mm_s=100,span_ms=198,
                  target_deg=[1]*5,travel_deg=[1]*5,response_ms=[None]*5,crossing=estimate)
    title,details = motion_text(report)
    assert "predicted arrival ≈ 9 mm (timing sensitive)" in title and "Peak 15.0 mm" in title
    assert "At arrival ≈ +100 mm/s (+100 to +100)" in details
    report["crossing"] = dict(estimate,speed_mm_s=-15,range_mm_s=[-33,7])
    assert "At arrival ≈ -15 mm/s (-33 to +7)" in motion_text(report)[1]
    assert "At arrival" not in motion_text(dict(report,crossing=None))[1]
    args["rows"] = args["rows"][:-2]
    assert crossing(**args) is None
    args["terminal"] = example()["rows"][-2]
    assert crossing(**args)==estimate


@pytest.mark.parametrize("issue",["jump","clock","empty","no_hold","unstable","missing","late"])
def test_crossing_abstains_on_unusable_evidence(issue):
    args = example()
    if issue=="jump":
        args["rows"][6]["q"][3] += .12
    elif issue=="clock":
        del args["rows"][5]
    elif issue=="empty":
        args["rows"] = []
    elif issue=="no_hold":
        args["rows"] = args["rows"][3:]
    elif issue=="unstable":
        args["rows"][1]["q"][3] = .012
    elif issue=="missing":
        args["approach"]["fall_ms"] = None
    elif issue=="late":
        args["approach"]["fall_ms"] = 25
    assert crossing(**args) is None


def test_response_gain_ignores_later_peak_and_compares_opposite_rule():
    class Model:
        def curve(self,mode):
            return np.array([0.,.03,.04 if mode=="carry" else .18,.24,.04,0.])
    assert opening_gain(Model(),"carry")==1.5
    assert opening_gain(Model(),"opposite")==1.
    assert opening_gain(Model(),"local")==1.
    with pytest.raises(ValueError):
        opening_gain(Model(),"unknown")


def test_report_separates_estimated_arrivals_and_observed_contacts():
    from scripts.bouncing.intercept_report import score
    r = dict(trigger=True,at=100,crossing=crossing(**example()),hits=[])
    hit = dict(ms=200,z=.036,speed=.08)
    result = score([r,dict(r,hits=[hit]),dict(r,crossing=None,trigger=False)])
    assert result==dict(attempts=3,activated=2,estimated=2,matched=1,time_mae_ms=1.,
                        height_mae_mm=.1,height_p50_p90_mm=[.1,.1],speed_mae_mm_s=20.)
