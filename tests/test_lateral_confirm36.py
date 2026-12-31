"""CL2036 public replay, alignment and comparison invariants."""
import json
import numpy as np
import pytest
from scripts.continual import lateral_confirm36 as trial
from scripts.continual import lateral_confirm36_report as report


def test_missing_camera_reference_matches_existing_cl2031_episode():
    i,j = 0,0
    spec = trial.field.room(i+trial.SHIFT,"same")
    law = trial.field.delivery.read(trial.field.delivery.fit.FIT)["kernels"]["same"]
    actor = trial.live.prior.player("curve")
    w,state = actor.weights(),actor.estimate().values()
    original = trial.field.episode(spec[j],law,i+trial.SHIFT,j,w,state,None)
    result = trial.episode(spec[j],law,i,j,w,state,np.zeros(3),None,0.)
    for key in ("command","start","end","reading","hits","combined","combined50","observed_pitch"):
        assert result[key]==original[key]
    assert result["angle"] is None


def test_ready_image_is_already_available_and_has_no_ball():
    import cv2
    cv2.setNumThreads(1)
    p = trial.field.room(trial.SHIFT,"desk")[0]
    first = trial.empty(p,0,0)
    changed = p.copy()
    changed[115:121] += .03
    second = trial.empty(changed,0,0)
    assert first.stamp<=first.processed<0.
    np.testing.assert_array_equal(first.bgr,second.bgr)
    assert not np.array_equal(first.bgr,trial.empty(p,0,4).bgr)
    assert trial.bias(0,"image")==0.
    for k in range(4):
        assert sum(trial.bias(i,"biased") for i in range(k,trial.N,4))==0.
    with pytest.raises(ValueError):
        trial.bias(2,"other")


def test_wrong_only_rotates_completed_supported_measurements():
    good,bad = {"signal":{"before":[0.]}},{"signal":None}
    assert trial.rotated([bad,bad])=={}
    assert trial.rotated([bad,good])=={}
    assert trial.rotated([bad,good,bad,good,good])=={1:3,3:4,4:1}


def test_opening_arm_intervention_and_camera_shifts_are_matched():
    for i in range(trial.N):
        original = trial.field.room(trial.SHIFT+i,"desk")
        for body in ("same","early","late"):
            test = trial.field.room(trial.SHIFT+i,body)
            assert np.all(test[:,106]==0.)
            test[:,106] = original[:,106]
            np.testing.assert_array_equal(test,original)
    streams = [trial.field.lenses(trial.SHIFT,i)._streams[0] for i in (0,4,7)]
    assert streams[0].cfg==streams[2].cfg and streams[0].cfg!=streams[1].cfg


def test_primary_replay_and_complete_scores():
    from pathlib import Path
    def paths(text):
        return sorted({row.replace(str(Path.cwd())+"/", "").replace("/workspace/Fly-Connectome/", "") for row in text.splitlines()})
    assert paths(trial.pins())==paths(trial.LOCK.read_text())
    sample = trial.archive.load(trial.ROOT/"absent-same.json.gz")
    report.verify(sample)
    for m in trial.MODES:
        rows = sample["histories"][m]
        assert all(row["angle"] is None for row in rows)
        assert all(not any(row["offset"]) for row in rows[:trial.N])
    assert any(any(row["offset"]) for row in sample["histories"]["drift"][trial.N:])
    summary = json.loads((trial.ROOT/"summary.json").read_text())
    for angle in trial.ANGLES:
        source = trial.archive.load(trial.ROOT/f"{angle}-report.json.gz")
        assert summary["decisions"][angle]==report.transfer(source["panels"])
        for body in trial.BODIES:
            detail = summary["panels"][angle][body]
            assert detail["coverage"]["n"]==128
            for score in detail["scores"].values():
                assert score["n"]==112
                for m in ("combined","combined50"):
                    assert np.all(np.diff(score[m])<=0)
    assert not summary["decisions"]["absent"]["criteria"]["open45"]


def test_diagnostics_reconcile_with_primary_pairs_and_triples():
    study = json.loads((trial.ROOT/"summary.json").read_text())["panels"]
    diagnosis = json.loads((trial.ROOT/"diagnosis.json").read_text())["panels"]
    for angle in trial.ANGLES:
        for body in trial.BODIES:
            x,y = study[angle][body],diagnosis[angle][body]
            stock,drift = (x["scores"][k]["combined"] for k in ("stock","drift"))
            assert y["both_pairs"]<=min(stock[2],drift[2])
            assert y["speed_mm_s"]["n"]<=x["coverage"]["signal"]
            assert y["radius_mm"]["n"]<=min(y["fourth"])
            assert sum(y["gain"].values())==x["contrasts"]["stock"]["combined"]["gained"]
            assert sum(y["loss"].values())==x["contrasts"]["stock"]["combined"]["lost"]
            assert sum(t["change"] for t in y["changes"])==drift[3]-stock[3]
