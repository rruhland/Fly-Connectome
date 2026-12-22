from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_return import Crossing, ReturnFit, follow


class Arm:
    def pose(self,q):
        result = np.zeros((len(q),6))
        result[:,0] = q[:,0]
        result[:,3] = q[:,3]
        result[:,5] = 1.
        return result


def flight():
    data = dict(active=.2,exchanges=[],samples=[])
    for i in range(25):
        t = i/30
        data["exchanges"].append(dict(sampled=t,ack=t+.001,late=False,
                                      q=[0.]*6,ref=[0.]*6,issued=[0.]*6))
        if i>=4:
            s = t-.05
            dt = abs(s-.372)
            data["samples"].append(dict(stamp=s,sampled=t,stereo=True,
                point=[.02+.05*s,.01,.026+1.8*dt-4.905*dt*dt]))
    return data


def test_forecast_before_contact_and_label_after_next_descent():
    data = flight()
    fit = ReturnFit()
    frozen = deepcopy(fit)
    results = follow(data,Arm(),dict(full=fit,frozen=frozen),frozen=("frozen",))
    first,second = results
    assert first["point"].contact==pytest.approx(.372)
    assert first["point"].issued<.372
    assert first["label"][0]>.68 and first["learned_at"]>first["label"][0]
    assert fit.count==1 and not frozen.count
    # The second command was already chosen when the crossing became visible.
    assert second["point"].issued<first["learned_at"]
    for row in results:
        np.testing.assert_array_equal(row["predictions"]["full"],row["predictions"]["frozen"])
    assert second["label"] is None
    np.testing.assert_allclose(first["label"][1],[.02+.05*first["label"][0],.01])
    assert fit.predict(first["point"])[0]>first["predictions"]["full"][0]


def test_acknowledgements_only_and_no_future_capture_leakage():
    data = flight()
    first = follow(data,Arm(),{})[0]["point"]
    data["exchanges"] = [r for r in data["exchanges"] if r["ack"]<=first.issued]
    last = data["exchanges"][-1]
    last["request"] = [99]*5
    same, = follow(data,Arm(),{})
    assert same["label"] is None
    np.testing.assert_array_equal(same["point"].features("full"),first.features("full"))
    last["issued"][3] = .01
    changed = follow(data,Arm(),{})[0]["point"]
    assert not np.array_equal(changed.features("full"),first.features("full"))
    for mode in ("ball","feedback","delayed"):
        np.testing.assert_array_equal(changed.features(mode),first.features(mode))
    last["late"] = True
    assert not follow(data,Arm(),{})


@pytest.mark.parametrize("heights",[
    [.09,.086,.06,.14,.13,.06],
    [.12,None,.13,.09,.06],
    [.16,.12,.09,.14,.11,.06],
])
def test_missing_or_low_return_never_pairs_to_later_flight(heights):
    watch = Crossing(SimpleNamespace(contact=1.))
    for i,z in enumerate(heights):
        p = None if z is None else np.array([.04,.01,z])
        assert watch.capture(1.12+.05*i,p) is None
    assert watch.expired


def test_capture_gap_and_reference_break_invalidate_labels():
    watch = Crossing(SimpleNamespace(contact=1.))
    assert watch.capture(1.15,np.array([0,0,.13])) is None
    assert watch.capture(1.30,np.array([0,0,.05])) is None
    assert watch.expired
    data = flight()
    data["exchanges"][18]["ref"][2] = 1.
    fit = ReturnFit()
    follow(data,Arm(),{"fit":fit})
    assert fit.count==0
    with pytest.raises(ValueError):
        fit.learn(None,[np.nan,0.])
    assert fit.count==0


def test_after_hold_persists_only_observed_returns_and_isolates_comparison(tmp_path):
    from scripts.bouncing.return_memory import remember, decode
    class MountedArm(Arm):
        sign = np.ones(5)
    arm = MountedArm()
    checkpoint = tmp_path/"return.json"
    data = flight()
    data.update(roll=0.,summary=dict(role="sweep",demo=False))
    def save(index):
        path = tmp_path/f"{index}.json"
        path.write_text(json.dumps(data))
        return path
    first = remember(save(1),arm,checkpoint)
    assert first["previous"]==0 and first["learned"]==1
    assert first["adaptive_mae_mm"]==first["frozen_mae_mm"]
    assert len(first["forecasts"])==2
    assert first["forecasts"][0]["learned_at"]>first["forecasts"][1]["ack"]
    assert remember(save(1),arm,checkpoint)==first
    original = checkpoint.read_bytes()
    assert remember(save(2),arm,checkpoint,comparison=True)==first
    assert (tmp_path/"comparison"/"return"/"2.json").exists()
    assert checkpoint.read_bytes()==original
    data["summary"]["role"] = "pan"
    second = remember(save(3),arm,checkpoint)
    assert second["previous"]==1 and second["learned"]==1
    assert second["adaptive_mae_mm"]<first["adaptive_mae_mm"]
    data["summary"]["demo"] = True
    with pytest.raises(ValueError,match="physical"):
        remember(save(4),arm,checkpoint)
    invalid = json.loads(original)["fit"]
    invalid["rhs"][0] = np.nan
    with pytest.raises(ValueError):
        decode(invalid)
