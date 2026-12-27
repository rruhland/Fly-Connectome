from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import ready_optical_check as reader, ready_optical_check_score as score


@pytest.fixture
def example():
    with ZipFile(score.PACKAGE) as z:
        return json.loads(z.read("example.json"))


def test_real_logger_subset_no_other_metadata_needed(example):
    expected = reader.inspect(example)
    assert expected["drift_mm_s"] == pytest.approx(-86.351849675)
    assert expected["gravity_deg"] == pytest.approx(.681778)
    assert expected["held_outlines"] == 5
    assert expected["largest_shift_deg"] < .2 and expected["lost_omissions"] == 0
    sample = example["samples"][0]
    example["table_processing"] = [[sample["stamp"], sample["sampled"], False]]
    # Ready roll is a joint survey result, not a transform for these marks.
    example.update(roll=80., summary=dict(demo=False, motion={"arbitrary":1}),
                   exchanges=[{"q":"irrelevant"}])
    assert reader.inspect(example) == expected


def test_partial_support_independent_of_wrist_and_outlines(example):
    del example["onset"]
    out = reader.inspect(example)
    assert out["drift_mm_s"] is None and out["blade_minus_gravity_deg"] is not None
    del example["table_outlines"]
    out = reader.inspect(example)
    assert out["blade_minus_gravity_deg"] is None and out["gravity_deg"] is not None
    for mark in example["marks"]:
        mark[0] = None
    assert all(reader.inspect(example)[k] is None for k in reader.VALUES)


def test_outline_rotation_registered_once_and_inconsistent_views(example):
    rotated = score.rotate(example, 5.)
    a, b = reader.inspect(example), reader.inspect(rotated)
    assert abs(b["gravity_deg"]-a["gravity_deg"]-5.) < .005
    assert abs(b["blade_minus_gravity_deg"]-a["blade_minus_gravity_deg"]) < .005
    example["table_outlines"][2] = rotated["table_outlines"][2]
    out = reader.inspect(example)
    assert out["blade_minus_gravity_deg"] is None
    assert out["drift_mm_s"] == a["drift_mm_s"]


def test_nonactivated_demo_and_incomplete_exports_rejected(example):
    for change in ({"active":None}, {"version":2}, {"summary":{"demo":True}},
                   {"survey":{"blade":[0,0,0]}}, {"marks":[]}, {"summary":{}}):
        with pytest.raises(ValueError):
            reader.inspect({**example, **change})
    for collection in ("table_outlines","samples","onset","marks","table_processing"):
        bad = deepcopy(example)
        if collection=="samples":
            bad["samples"][1]["stamp"] = bad["samples"][0]["stamp"]
        elif collection=="onset":
            bad["onset"]["wrist"][1] = [150.,151.]
        elif collection=="marks":
            bad["marks"][1][1][1] = float("nan")
        elif collection=="table_processing":
            bad[collection] = [[bad["samples"][0]["stamp"], 1000., True]]
        else:
            bad["table_outlines"][1][1] = [[1, 2], [3, 4]]
        with pytest.raises(ValueError):
            reader.inspect(bad)


def test_kit_local_only_and_mixed_folder(tmp_path, example):
    with ZipFile(score.PACKAGE) as z:
        assert set(z.namelist())=={"example.json", "START.md", "ready_optical_check.py"}
        assert z.read("ready_optical_check.py")==Path(reader.__file__).read_bytes()
        script = tmp_path/"ready_optical_check.py"
        script.write_bytes(z.read(script.name))
    (tmp_path/"a-sensitive-name.json").write_text(json.dumps(example))
    (tmp_path/"b-sensitive-name.json").write_text('{"private":"bad data"}')
    before = {p.name:p.read_bytes() for p in tmp_path.iterdir()}
    run = subprocess.run([sys.executable,"-I","-B",str(script),str(tmp_path),"--json"],
                         capture_output=True, text=True)
    assert run.returncode==1 and not run.stderr
    assert all(s not in run.stdout for s in ("sensitive", "private", "bad data", str(tmp_path)))
    rows = json.loads(run.stdout)["drops"]
    assert rows[0] == reader.inspect(example) and "error" in rows[1]
    assert before == {p.name:p.read_bytes() for p in tmp_path.iterdir()}


def test_checked_archive_matches_three_actors():
    data = json.loads(gzip.decompress(score.OUT.read_bytes()))
    for path, digest in data["pins"].items():
        if ":" not in path:
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
    assert score.stats(data["rows"])==data["stats"]
    assert data["stats"]["holds"]==12
    for name in reader.VALUES:
        assert data["stats"][name]["shared"]==72
        assert not data["stats"][name]["mismatch"]
        assert not data["stats"][name]["different"]
    assert all(row["blade_minus_gravity_deg"] is None for row in data["older"])


def test_missing_exposures_keep_alignment_and_can_erase_support(example):
    from scripts.continual.ready_optical_cadence import OUT, thin
    truncated = thin(example, 2, (0,))
    assert truncated['active'] == example['active']
    assert len(truncated['samples']) == len(truncated['marks']) == len(truncated['onset']['wrist'])
    result = reader.inspect(truncated)
    assert result['gravity_deg'] is result['blade_minus_gravity_deg'] is None
    records = json.loads(OUT.read_bytes())
    for path, digest in records['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==digest
    assert records['stats']['alternate']['gravity_deg']['supported']==0
    assert records['stats']['alternate']['drift_mm_s']['supported']==12
