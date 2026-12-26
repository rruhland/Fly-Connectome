"""CL1450. No device interface. Exercise identity, expiry and persisted state."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

from scripts.continual import receipt_identity as adapter, receipt_identity_score as score


@pytest.fixture(scope="module")
def data():
    from scripts.continual.ready_feedback_score import convert
    path = score.PRIMARY/"cl1420/vision/local/part-1.json.gz"
    with gzip.open(path) as f:
        return [convert(r) for r in json.load(f)]


def test_true_repeat_preserves_proposals_and_skips_weight(data):
    trial = adapter.Session()
    for record in data[:7]:
        assert trial.replay(record)["lesson"]=="learned"
    saved = json.loads(json.dumps(trial.save()))
    repeat = data[7]
    restored = adapter.Session(saved)
    out = restored.replay(repeat)
    assert out["lesson"]=="repeated movement" and out["proposals"]
    assert out==trial.replay(repeat)
    assert trial.save()==restored.save()
    assert restored.arm.save()==saved["arm"] and len(restored.records)==8
    assert adapter.arm.fingerprint(adapter.tape_of(data[5])) != adapter.arm.fingerprint(adapter.tape_of(repeat))
    assert adapter.movement(adapter.tape_of(data[5])) == adapter.movement(adapter.tape_of(repeat))
    again = adapter.Session(restored.save())
    for item in (data[5],repeat,score.shifted(repeat)):
        with pytest.raises(ValueError,match="Repeated Ready record"):
            again.replay(item)
        assert again.save()==trial.save()


def test_reimport_does_not_depend_on_metadata_or_absolute_times(data):
    trial = adapter.Session()
    trial.replay(data[0])
    saved = trial.save()
    changed = score.shifted(data[0])
    changed["summary"]["name"]="new export"
    with pytest.raises(ValueError, match="Repeated Ready record"):
        trial.replay(changed)
    assert trial.save()==saved
    # A distinct optical record can still contain the same pitch movement.
    m = next(m for m in changed["marks"] if m[1])
    m[1][0]+=.25
    assert trial.replay(changed)["lesson"]=="repeated movement"
    assert trial.arm.save()==saved["arm"]


def test_bad_tail_order_or_inactive_never_modifies_state(data):
    trial = adapter.Session()
    trial.replay(data[1])
    saved = trial.save()
    with pytest.raises(ValueError, match="later activation"):
        adapter.Session(saved).replay(data[0])
    for bad in ("ref","stamp","missing"):
        failed = deepcopy(data[2])
        if bad=="ref":
            failed["exchanges"][-1]["ref"][1]+=.1
        elif bad=="stamp":
            failed["samples"][-1]["stamp"]+=1
        else:
            failed.pop("onset")
        with pytest.raises(ValueError):
            trial.replay(failed)
        assert trial.save()==saved
    assert trial.replay(data[-1])["lesson"]=="inactive"
    assert trial.save()==saved


def test_resolution_and_ambiguity():
    tape = [(0.,(0.,)*3,(0.,)*3),(33.,(.25,0.,0.),(.1,0.,0.))]
    key = adapter.movement(tape)
    assert key==adapter.movement(score.altered(tape,milliseconds=.00049))
    assert key!=adapter.movement(score.altered(tape,milliseconds=.00051))
    assert key!=adapter.movement(score.altered(tape,counts=1))
    assert key!=adapter.movement(score.altered(tape,milliseconds=1))


def test_missing_or_inconsistent_record_index(data):
    trial = adapter.Session()
    trial.replay(data[0])
    saved = trial.save()
    for broken in (saved["arm"],dict(saved,records=[]),dict(saved,records=saved["records"]*2),
                   dict(saved,end=None),dict(saved,records=[["f"*64]*3])):
        with pytest.raises(ValueError):
            adapter.Session(broken)


def test_profile_cli_preserves_prior_file(data,tmp_path,monkeypatch,capsys):
    folder = tmp_path/"input"
    folder.mkdir()
    path = folder/"one.json"
    path.write_text(json.dumps(data[0]))
    saved = tmp_path/"saved.json"
    argv = ["receipt_identity",str(folder),"--save",str(saved),"--json"]
    monkeypatch.setattr(sys,"argv",argv)
    adapter.main()
    first = saved.read_bytes()
    assert json.loads(capsys.readouterr().out)["rows"][0]["lesson"]=="learned"
    with pytest.raises(SystemExit):
        adapter.main()
    assert saved.read_bytes()==first
    path.write_text(json.dumps(data[1]))
    monkeypatch.setattr(sys,"argv",["receipt_identity",str(folder),"--resume",str(saved),"--json"])
    adapter.main()
    assert json.loads(capsys.readouterr().out)["rows"][0]["lesson"]=="learned"
    assert saved.read_bytes()==first


def test_pinned_equivalence_and_collision_audit():
    saved = json.loads((score.ROOT/"results.json").read_text())
    for path,token in saved["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==token,path
    assert len(saved["pairs"])==1 and not saved["pairs"][0]["same_evidence"]
    assert saved["collisions"]["merged"]==saved["collisions"]["split"]==0
    for group in (saved["counts"],saved["desk"]["counts"]):
        assert group["rebased"]==group["ms"]==group["count"]>group["exact"]
    for session in saved["sessions"].values():
        assert max(session["adapter"].values())<1e-10
        assert session["body_error"]<1e-10
