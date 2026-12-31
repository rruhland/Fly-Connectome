import json
from copy import deepcopy

import numpy as np
import pytest

from scripts.continual import desk_transfer37_score as score
from scripts.continual.desk_transfer37_score import task, delivery, challenge


def summary():
    return json.loads(score.OUT.read_bytes())


@pytest.mark.parametrize("i", [0, 4, 10])
def test_placement_changes_without_a_controller_signal(i):
    mounts=[]
    for j in range(5):
        proxy=task.sensor(i,j,"proxy")
        raw=task.sensor(i,j,"mjpg").pair
        for a,b in zip(proxy._streams, raw._streams, strict=True):
            assert a.cfg==b.cfg and a.rig==b.rig
            assert a.next==b.next and b.cfg.samples==11 and b.full is not None
            assert a.full is None
        mounts.append(raw._streams[0].rig)
    assert mounts[0]==mounts[1]==mounts[3]==mounts[4]!=mounts[2]
    with pytest.raises(ValueError):
        task.sensor(i,5,"mjpg")


def test_measurement_before_contact_is_separate_from_intention():
    record=summary()["visible"]["mjpg"]
    main=record["motors"]["drift"]
    assert (main["armed"], main["issued_pre"], main["measured_pre"])==(58,57,22)
    assert main["both"]["first_to_four_and_eight"]==[28,2,0,0,0]
    assert not record["confirms"]


def test_unchanged_public_input_sufficient_for_all_decisions():
    data=delivery.read(task.path(1,"mjpg"))
    for row in data["rows"]:
        row.pop("hits")
        row.pop("observed_pitch")
    data.pop("params")
    data.pop("response")
    rows=score.check(data)
    assert len(rows["drift"])==5
    for name in task.ROLES:
        assert rows["drift"][0]["command"]==rows[name][0]["command"]


def test_unavailable_frame_rejected_on_replay():
    history=delivery.read(task.path(0,"mjpg"))
    row=deepcopy(history["rows"][0])
    row["log"][0][3][0]["processed"]=.01
    with pytest.raises(AssertionError):
        score.replay(row,task.live.prior.player("curve"),np.zeros(3))


def test_rerender_angled_drop_and_passive_pair():
    import cv2
    cv2.setNumThreads(1)
    data=delivery.read(challenge.PATH)
    assert score.support(data)==summary()["held"]
    _,_,params,law=task.body(0)
    candidate=challenge.observe(0,params[0],law,"oblique")
    assert json.loads(json.dumps(candidate))==data["rows"][0]["results"]["oblique"]
    for element in data["rows"]:
        cases=element["results"]
        n=element["different"]
        assert cases["drop"]["hashes"][:n]==cases["line"]["hashes"][:n]
        assert cases["drop"]["rows"][:n]==cases["line"]["rows"][:n]
    assert summary()["held"]["before_difference"]["cross"]==6


def test_original_targets_reissued_after_controlled_change():
    data=delivery.read(score.swaps.OUT)
    old=data["results"]["receipt"][1]
    rebuilt=score.swaps.pair(1,"receipt")
    for a,b in zip(rebuilt,old,strict=True):
        for k in ("command","hits","both","both50","coast","held_axes"):
            assert a[k]==b[k]
