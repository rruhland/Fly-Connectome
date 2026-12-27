"""CL1908. Separate kept skills, timing protection and pair restrictions."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
ROOT = Path("artifacts/cl1908_motor_rehearsal")
MODES = ("recent","rehearsal")
ROLES = ("base",*MODES,"fixed","clock","neutral")
RESULT = ROOT/"results.json.gz"
JOINT = ROOT/"joint.json.gz"


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def fitpath(name):
    return ROOT/(name+".json.gz")


@pytest.mark.parametrize("name",MODES)
def test_selection(name):
    model = read(fitpath(name))
    j = np.array(model["stats"])[0].argmax()
    assert model["selected"]==j and model["trace"][j]["w"]==model["w"]
    assert not any("/cl1889_setup_generalization/active-" in p for p in model["pins"])


def test_rows():
    study = read(RESULT)
    for name,rows in study["rows"].items():
        for k in ROLES:
            r = study["report"][name][k]
            assert r["n"]==sum(t[k]["shifts"][6] for t in rows)
            assert r["strong"]==sum(min(t[k]["upper"]) for t in rows)
            assert r["displaced"][0]==sum(t["base"]["n"]>0 and t[k]["n"]==0 for t in rows)
            for t in rows:
                assert t[k]["n"]>=t[k]["floor"]
                assert all(a>=b for a,b in zip(t[k]["shifts"],t[k]["upper"],strict=True))


def test_upper_bounds():
    a = read(JOINT)["rows"]
    assert sorted(t["i"] for t in a)==list(range(24))
    for t in a:
        assert t["base"]<=t["common"]<=t["both"]
        assert "base" in set(t["constant"])&set(t["speed"])
    assert any(t["common"]>t["base"] for t in a)
    assert any(t["common"]<t["both"] for t in a)


def test_pins():
    for file in [JOINT,RESULT,*map(fitpath,MODES)]:
        for p,digest in json.loads(gzip.decompress(file.read_bytes()))["pins"].items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
