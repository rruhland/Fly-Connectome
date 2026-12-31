"""CL2067 archived evidence, optical ambiguity and isolation checks."""
from copy import deepcopy
from io import BytesIO
import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import ready_flex67 as f, ready_flex67_build as b, ready_flex67_cli as cli


def report():
    return json.loads((b.ROOT/"summary.json").read_bytes())


def test_constant_and_persistent_response_against_direct_sum():
    times = [0., .033, .068, .100, .129, .171, .2, .24]
    z = [0., 0., 4., 14., 14., 14., 14., 14.]
    p = f.Trajectory()
    for t,y in zip(times,z):
        p.append(t,y)
    for t in [*times,.035,.101,.221]:
        expected = [b.direct(times,z,t,m) for m in (*f.BENDS,())]
        assert p.at(t) == pytest.approx(expected,abs=1e-10)
    assert p.at(.13)[-1] == p.at(.24)[-1]
    assert abs(p.at(.13)[0]-p.at(.24)[0]) > 1.


def test_irregular_shutter_and_future_prefix():
    p = f.Trajectory()
    t = [0., .041,.075,.092,.124,.160]
    y = [0., 1., 4., 18., 12.,10.]
    for a,z in zip(t,y):
        p.append(a,z)
    before = list(p.predictions(.154))
    for age, predicted in zip(f.AGES,before):
        for j,modes in enumerate((*f.BENDS,())):
            truth = b.mean(b.direct(t,y,.154-age*.001+delta,modes) for delta in f.SHUTTER)
            assert predicted[j] == pytest.approx(truth,abs=1e-10)
    p.append(.193,100.)
    assert before == list(p.predictions(.154))
    with pytest.raises(ValueError):
        p.at(.194)
    with pytest.raises(ValueError):
        p.append(.249,-5.)
    with pytest.raises(ValueError):
        f.Check().observe(0.,[0.]*3,[(.1,10.)])


def test_prior_is_chosen_before_future_errors():
    rows = [f.reader.load(p) for p in b.EXAMPLES]
    prefix = f.evaluate(rows[:2])
    whole = f.evaluate(rows)
    assert whole["offers"][:2] == prefix["offers"]
    assert whole["updates"] == prefix["updates"] == 2
    assert whole["support"] == prefix["support"]
    assert whole["offers"][-1]["compared"] > 8
    assert not whole["offers"][-1]["eligible"]
    state = f.Memory()
    m0,m1 = [f.measure(f.reader.parse(r)) for r in rows[:2]]
    assert state.error(m0) == m0.frozen
    state.add(m0)
    assert state.error(m1) == m1.errors[m0.errors.index(min(m0.errors))]
    assert state.error(m1) == whole["offers"][1]["carried"]


def test_missing_ball_or_logged_estimate_is_not_a_blade():
    record = f.reader.load(b.EXAMPLES[0])
    original = f.evaluate([record])
    for m,s in zip(record["marks"],record["samples"]):
        m[1] = s["point"] = None
    assert f.evaluate([record]) == original
    for m in record["marks"]:
        m[0] = None
    result = f.evaluate([record])
    assert result["updates"] == 0
    assert result["offers"][0]["carried"] is None
    assert result["offers"][0]["missing"] > 8


def test_too_little_or_unexplained_motion():
    record = f.reader.load(b.EXAMPLES[0])
    stuck = deepcopy(record)
    for m in stuck["marks"]:
        m[0] = stuck["survey"]["blade"][:2]
    assert f.evaluate([stuck])["updates"] == 0
    for m in record["marks"]:
        if m[0]:
            m[0][1] += 40.
    result = f.evaluate([record])
    assert result["support"]["status"] == "outside library"
    assert cli.overlap(result["support"],[[1,"D",40]],5) is None


def test_quiet_window_covers_all_exposure_hypotheses():
    c = f.Check()
    for k in range(8):
        c.observe(.030*k,[0.,0.,0.],[(.030*k,k*1.1)] if k in (5,6) else [])
    yes = c.finish(quiet=[True]*7)
    assert yes.quiet_pairs == yes.shifted_pairs == 1
    for i in (1,2,3,4,5):
        quiet = [True]*7
        quiet[i] = False
        assert not c.finish(quiet=quiet).quiet_pairs
    assert yes.reasons


def test_source_receipt_clock_and_mark_are_checked():
    record = f.reader.load(b.EXAMPLES[0])
    for mode in ("clock","receipt","duplicate"):
        r = deepcopy(record)
        if mode == "clock":
            r["table_processing"][0][1] = r["samples"][0]["sampled"]+1.
        elif mode == "receipt":
            r["exchanges"][-1]["issued"][1] += 1.
        else:
            r["samples"][1]["stamp"] = r["samples"][0]["stamp"]
        with pytest.raises(f.reader.InvalidRecord):
            f.evaluate([r])


def test_strict_sessions_never_open_paths_or_devices(tmp_path,monkeypatch):
    p = tmp_path/"drop.json"
    p.write_bytes(b.EXAMPLES[0].read_bytes())
    (tmp_path/"link.json").symlink_to(p)
    monkeypatch.chdir(tmp_path)
    for bad in (str(p),"link.json","../drop.json","AUX.json","NUL.json","COM1.json","d/s.json"):
        with pytest.raises(ValueError):
            list(cli.records([bad]))
    assert list(cli.records(["drop.json"]))


def test_no_extraction_or_corrupt_member_acceptance(tmp_path):
    archive = BytesIO(b.APP.read_bytes())
    with ZipFile(archive,"a") as z:
        z.writestr("../bad","ignored")
    with pytest.raises(ValueError):
        cli.contents(archive)
    assert not list(tmp_path.iterdir())


def isolated(tmp_path,*args,success=True):
    before = {p.name:p.read_bytes() for p in tmp_path.iterdir()}
    r = subprocess.run([sys.executable,"-I","-S","-B",b.APP.resolve(),*args],
                       text=True,capture_output=True,cwd=tmp_path,timeout=15)
    assert before == {p.name:p.read_bytes() for p in tmp_path.iterdir()}
    if success:
        assert r.returncode == 0, r.stderr
        return r.stdout
    assert r.returncode == 2 and not r.stdout and "Traceback" not in r.stderr
    return r.stderr


def test_portable_examples_and_unflagged_session(tmp_path):
    assert json.loads(isolated(tmp_path,"demo","--json")) == report()["demo"]
    for p in b.EXAMPLES:
        (tmp_path/p.name).write_bytes(p.read_bytes())
    raw = isolated(tmp_path,"review","001.json","002.json","003.json","--json")
    assert json.loads(raw) == report()["synthetic"]
    assert not any(s in raw for s in ("001.json","2592099","home","issued","samples"))
    item = f.reader.load(b.EXAMPLES[0])
    item.pop("synthetic")
    (tmp_path/"001.json").write_text(json.dumps(item))
    assert "Local Ready copies" in isolated(tmp_path,"review","001.json")
    isolated(tmp_path,"review","001.json","002.json",success=False)


def test_damaged_or_reversed_copy_rejected_without_report(tmp_path):
    for p in b.EXAMPLES:
        (tmp_path/p.name).write_bytes(p.read_bytes())
    for i,j in ((2,1),(1,1)):
        isolated(tmp_path,"review",f"00{i}.json",f"00{j}.json",success=False)
    private = "do_not_print.json"
    (tmp_path/private).write_text('{"version":3,"version":3}')
    assert private not in isolated(tmp_path,"review","001.json",private,success=False)


def test_displays_ambiguity_and_respects_support():
    d = report()["history"]
    logs = json.loads((b.ROOT/"records.json").read_bytes())
    assert len(logs) == 64 and d["totals"]["waits"] == 10
    assert d["results"]["later"]["n"] == 46
    assert d["results"]["later"]["first"]["mae"] == d["results"]["later"]["carried"]["mae"]
    assert all(row["model"] in row["exact"] for row in d["final"])
    assert sum(row["support"]["status"]=="ambiguous" for row in d["final"]) == 3
    for row in d["final"]:
        s = row["support"]
        assert sum(len(q) for x in s["ranges"].values() for q in x["scales_by_age"]) == s["hypotheses"]


def test_real_clock_stress_is_explicitly_inconclusive():
    stress = report()["stress"]
    for role in (*f.NAMES,"intermediate"):
        s = stress[role]
        assert s["perturbed"]["updates"] == 6
        assert s["perturbed"]["final"]["status"] == "ambiguous"
        assert s["misregistered"]["final"]["status"] == "outside library"
        assert s["silent"]["updates"] == s["stuck"]["updates"] == 0
