import gzip
import json
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1931_first_material")


def read(file):
    return json.loads(gzip.decompress((ROOT/file).read_bytes()))


def test_action_depends_only_on_last_chosen_rebound():
    data = read("history.json.gz")
    for role in ("latest","ema","first","mean","reverse"):
        for i,t in enumerate(data["paths"][role]):
            if i%6==0:
                memory = []
            assert t["retained"]==len(memory)
            if not memory:
                assert t["j"]==1
            else:
                ratio = memory[-1]
                if role=="ema":
                    ratio = memory[0]
                    for x in memory[1:]:
                        ratio = .5*(ratio+x)
                elif role=="first":
                    ratio = memory[0]
                elif role=="mean":
                    ratio = np.mean(memory)
                assert t["j"]==(int(ratio<.58)^int(role=="reverse"))
            choice = ("rehearsal","broad")[t["j"]]
            assert data["paths"][choice][i]["cue"]==t["cue"]
            assert data["paths"][choice][i]["n"]==t["n"]
            if t["cue"] is not None:
                memory.append(t["cue"])


def test_no_later_images_before_action_change():
    results = read("results.json.gz")
    assert len(results["proofs"])==26
    assert len(results["rows"])==24
    assert all(not p["removed"] for p in results["proofs"])
    for row in results["rows"]:
        a,b = row["first_command"],row["first_visual"]
        assert b is None or a is not None and a<b


def test_no_power_created_by_old_camera_history():
    mechanical = read("../cl1926_impact_coverage/results.json.gz")
    archived = {r["i"]:r["broad"]["n"] for k in ("ordinary","soft") for r in mechanical["rows"][k]}
    data = read("history.json.gz")
    assert archived=={r["i"]:r["n"] for r in data["paths"]["broad"]}


def test_order_sensitivity_does_not_change_constant_movements():
    data = json.loads((ROOT/"ordering.json").read_text())
    for kind,groups in data["scores"].items():
        assert all(g["count"]==(720 if kind=="free" else 48) for g in groups)
        for role in ("broad","rehearsal"):
            i = data["roles"].index(role)
            assert all(g["low"][i]==g["high"][i] for g in groups)
