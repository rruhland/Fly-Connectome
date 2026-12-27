"""CL1909. Check the evidence streams, four histories and timing controls."""
import gzip
import json
import numpy as np
import pytest
from scripts.continual import motion_return_report as report


@pytest.fixture(scope="module")
def study():
    return json.loads(gzip.decompress(report.RESULT.read_bytes()))


def test_matches(study):
    assert len(study["rows"])==24
    assert len(study["proofs"])==26 and study["holds"]==[24,25]
    assert all(len(v)==3 and not any(t["removed"] for t in v) for v in study["proofs"])
    for r in study["rows"]:
        assert r["seed"]==190901+r["i"]
        for k in report.ROLES:
            y = r[k]
            assert y["start"]==r["start"] and y["stop"]>=r["stop"]
            if y["first_command"] is not None:
                assert y["first_command"]>=r["start"]
                assert y["first_visual"]>y["first_command"]
            assert y["state"]==r["base"]["state"]


@pytest.mark.parametrize("k",report.ROLES)
def test_history(study,k):
    summary = json.loads((report.ROOT/"summary.json").read_text())["stats"][k]
    n = np.reshape([r[k]["n"] for r in study["rows"]],(4,6))
    np.testing.assert_array_equal(n.sum(1),summary["history"])
    np.testing.assert_array_equal(n[:,0],summary["first"])
    assert sum(summary["groups"])-max(summary["groups"])==summary["omit"]
    assert n.sum()==study["report"][k]["n"]
    for r in study["rows"]:
        for z in (r[k],r[k]["fixed"]):
            assert z["n"]==z["shifts"][6] and z["high"]==z["upper"][6]
            assert z["floor"]==min(z["shifts"]) and z["strong"]==min(z["upper"])
            assert np.all(np.array(z["shifts"])>=z["upper"])
