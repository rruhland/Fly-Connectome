"""CL2085. Numeric v3 replay, timing, isolation, and response to actual issues."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import ready_transfer85 as learner, ready_transfer85_cli as cli
from scripts.continual.ready_transfer85_queue import DeskQueue

ROOT = Path("artifacts/cl2085_ready_transfer")
APP = (ROOT/"ready-transfer.pyz").resolve()
EX = Path("artifacts/cl1952_field_receipts/example")
NAMES = ("001.json", "002.json", "003.json")


@pytest.fixture(scope="module")
def contents():
    return cli.contents(APP)


def record(i=0):
    return learner.reader.load(EX/NAMES[i])


def launch(folder,*args,ok=True):
    before = {p.name:p.read_bytes() for p in folder.iterdir() if p.is_file()}
    result = subprocess.run([sys.executable,"-I","-S","-B",APP,*args],cwd=folder,
                            capture_output=True,text=True,timeout=20)
    assert before == {p.name:p.read_bytes() for p in folder.iterdir() if p.is_file()}
    if ok:
        assert result.returncode == 0,result.stderr
        return result.stdout
    assert result.returncode == 2 and not result.stdout and "Traceback" not in result.stderr
    return result.stderr


def test_isolated_demo(tmp_path):
    result = json.loads(launch(tmp_path,"demo","--json"))
    assert result == json.loads((ROOT/"demo.json").read_bytes())
    for rows in result["histories"].values():
        assert len(rows)==8 and all(o["changed_vs_issue"]==0 for o in rows)
        assert not rows[4]["active"] and rows[4]["next_updates"]==rows[3]["next_updates"]
    s = result["histories"]["prepared"]
    assert [r["observed_offset"] for r in s[1:]] == [r["posture_next"]["carry"] for r in s[:-1]]
    assert all(r["observed_offset"]==0 for r in result["histories"]["neutral"])
    with ZipFile(APP) as z:
        assert set(z.namelist())==cli.FILES|{"manifest.json"}
        assert not any(key in z.read("demo.json") for key in (b"hits",b"combined",b"trace",b"initial_memory"))


def test_isolated_examples_and_fresh_memory(tmp_path):
    for name in NAMES:
        (tmp_path/name).write_bytes((EX/name).read_bytes())
    output = launch(tmp_path,"review",*NAMES,"--json")
    assert all(x not in output for x in (*NAMES,"2592099","home","limits","power"))
    d = json.loads(output)
    assert d == json.loads((ROOT/"review.json").read_bytes())
    rows = d["offers"]
    assert [r["prior_updates"] for r in rows] == [0,1,2]
    assert [r["next_posture_updates"] for r in rows] == [1,2,2]
    assert [r["observed_offset"] for r in rows] == [0,0,0]
    assert rows[1]["changed_vs_frozen"]==7 and rows[1]["posture_before"]["carry"]==12
    first = rows[1]["first_difference"]
    assert first["carry"]==[3,8,8] and first["frozen"]==[8,8,8]
    assert first["observed_issue"]==[7,8,8] and first["measured_next"]==[1,2,1]
    assert not rows[2]["first_difference"]["logged_active"]
    assert rows[2]["first_difference"]["observed_issue"] is None
    assert json.loads(launch(tmp_path,"review",*NAMES[:2],"--json"))["offers"] == rows[:2]
    assert json.loads(launch(tmp_path,"review",NAMES[1],"--json"))["offers"][0]["changed_vs_frozen"]==0


def test_native_ordering_and_synthetic_mixing(contents):
    model,_ = contents
    run = learner.Session(model)
    d = record()
    d.pop("synthetic")
    d["start"] = d["exchanges"][0]["start"]-.020
    run.consume(d)
    prior = run.memory
    for wrong in (record(1),d):
        with pytest.raises(ValueError):
            run.consume(wrong)
        assert prior is run.memory
    bad = record(1)
    bad.pop("synthetic")
    bad["start"] = bad["samples"][0]["stamp"]
    with pytest.raises(ValueError):
        run.consume(bad)


@pytest.mark.parametrize("field",["ack","issued","marks","end"])
def test_bad_suffix_cannot_change_committed_memory(contents,field):
    model,_ = contents
    s = learner.Session(model)
    s.consume(record())
    old = s.memory
    d = record(1)
    if field=="ack":
        d["exchanges"][-1]["ack"] += .07
    if field=="issued":
        d["exchanges"][-1]["issued"][1] += .02
    if field=="marks":
        d["marks"].pop()
    if field=="end":
        d["summary"].pop("end")
    with pytest.raises(ValueError):
        s.consume(d)
    assert s.memory is old
    assert s.consume(record(1)).after.curve.count==2


def test_no_borrowing_from_proposal_or_terminal(contents):
    model,_ = contents
    s = learner.Session(model)
    a = s.consume(record())
    b = s.consume(record(1))
    assert a.observed==b.observed==0
    assert b.before.stage.propose(model)==12
    assert len(b.proposals["carry"])==len(b.attempt.steps)-1
    assert b.attempt.steps[-1].receipt is None
    assert b.error == pytest.approx(b.velocity[1]-b.velocity[0]*model["response"][0])
    assert b.report(model)["moved_after_retained"]>0
    assert s.consume(record(2)).after is b.after


def test_ignore_checkpoint_and_logged_estimates(contents):
    model,_ = contents
    d = record()
    x = learner.Session(model).consume(d)
    d.update(initial_memory={"score":1e99},stance=[0,11,11],table_transforms=False)
    d["summary"]["updates"] = 10000000
    for f in d["samples"]:
        f["point"] = None
    y = learner.Session(model).consume(d)
    assert x.proposals==y.proposals and x.after==y.after


def test_first_decision_precedes_request_and_receipt(contents,monkeypatch):
    model,_ = contents
    order = []
    old = learner.Player.predict
    def spy(self, obs):
        assert all(x is None for x in (obs.since_activation,obs.home,obs.limits,obs.start))
        assert all(f.point is None for f in obs.frames)
        order.append(obs.time)
        return old(self,obs)
    monkeypatch.setattr(learner.Player,"predict",spy)
    d = record()
    del d["exchanges"][0]["request"]
    with pytest.raises(ValueError):
        learner.Session(model).consume(d)
    assert order==[0.,0.,0.]


def test_prepared_records_require_independent_reference(contents):
    model,demo = contents
    record = demo["series"]["prepared"][0]
    row = learner.replay(record,model,learner.Memory(),reference=demo["reference"])
    learner.verify_simulation(row,model=model,posture=True)
    missing = learner.replay(record,model,learner.Memory())
    assert row.observed == 3 and not missing.observed
    assert row.after.stage != missing.after.stage
    with pytest.raises(ValueError):
        learner.verify_simulation(missing,model=model,posture=True)
    with pytest.raises(ValueError):
        learner.observed_offset((0,0,0,learner.base.TICK,0),(0,)*5)


def test_reject_changed_held_reference(contents):
    model,_ = contents
    s = learner.Session(model)
    s.consume(record())
    d = record(1)
    for r in [*d["exchanges"], d["terminal_feedback"]]:
        for key in ("ref","q","issued"):
            if key in r:
                for i in (2,3):
                    r[key][i] += learner.base.TICK
    for i in (2,3):
        d["home"][i] += learner.base.TICK
    with pytest.raises(ValueError,match="Changed held target"):
        s.consume(d)


def test_path_exclusion_and_no_partial_output(tmp_path):
    (tmp_path/NAMES[0]).write_bytes((EX/NAMES[0]).read_bytes())
    (tmp_path/"secret.json").write_text('{"version":3,"version":3}')
    for name in ("secret.json","../folder/private.json","NUL.json",NAMES[0]):
        error = launch(tmp_path,"review",NAMES[0],name,ok=False)
        assert name not in error


def side(t):
    return learner.reader.Frame(t,t+.004,(20.,40.),(20.,15.,6.),None,None,None,False,None)


def test_latest_per_read_and_repeated_wrist():
    a,b = (.101,.103,(10.,10.,4.)), (.132,.133,(12.,15.,4.))
    new = DeskQueue()
    early = new.deliver(.14,[side(.100),side(.130)],[a,b])
    assert early[0].wrist==early[1].wrist==b[-1] and early[1].wrist_repeated
    assert not early[0].wrist_repeated
    assert DeskQueue(nearest=True).deliver(.14,[side(.100)],[a,b])[0].wrist==a[-1]
    assert new.deliver(.17,[side(.158)],[])[0].wrist_repeated


def test_no_recovery_of_unseen_wrist_or_point():
    f = replace(side(.1),wrist=(10.,10.,4.),wrist_stamp=.1,wrist_processed=.102,point=(1.,2.,3.))
    completed = [(.1,.102,f.wrist),(.126,.127,None),(.155,.16,(15.,20.,5.))]
    result = DeskQueue().deliver(.161,[f],completed)[0]
    assert result.point is result.wrist is result.wrist_stamp is result.wrist_processed is None


def test_frames_cannot_arrive_early_or_out_of_order():
    with pytest.raises(ValueError):
        DeskQueue().deliver(.1,[side(.099)],[])
    with pytest.raises(ValueError):
        DeskQueue().deliver(.11,[side(.1)],[(.108,.111,None)])
    q = DeskQueue()
    q.deliver(.11,[side(.1)],[])
    with pytest.raises(ValueError):
        q.deliver(.14,[side(.1)],[])


def test_saved_responsive_control_and_replay():
    data = json.loads((ROOT/"summary.json").read_bytes())
    rows = data["responsive"]["all"]
    assert len(rows["changes"])==18 and all(v["read"]<v["measured_read"] for v in rows["changes"])
    assert rows["scores"]["neutral"]["all"]["reach"]==rows["scores"]["reset"]["all"]["reach"]
    assert rows["comparisons"]["carry_old_carry"]["command_changed"]==0
    assert all(v["changed_vs_issue"]==0 for v in data["replay"].values())
    assert sum(x["reads"] for x in data["replay"].values())+data["frozen_verified_reads"]==21360
    assert data["replay"]["old_carry"]["missing_reference_offers"]==58
