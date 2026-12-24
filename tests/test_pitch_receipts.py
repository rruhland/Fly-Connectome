import json
from pathlib import Path

from scripts.continual import pitch_receipts as study


def archive():
    return json.loads((study.ROOT / "results.json").read_text())


def test_inventory_and_aligned_goals():
    d = archive()
    for path, expected in d["hashes"].items():
        assert study.digest(Path(path)) == expected
    rows = d["rows"]
    assert [r["seed"] for r in rows] == list(range(84501, 84517))
    assert [r["seed"] for r in rows if r["first"] is None] == [84501, 84504, 84508, 84512, 84516]
    for row in rows:
        if row["first"] is None:
            continue
        a, b = row["carry"], row["frozen"]
        assert a["before"] == b["before"] == 1
        assert a["prior_writes"] == b["prior_writes"]
        assert all(a["readout"][k] == b["readout"][k] == v for k, v in row["target"].items())
        assert row["measured_change"] == row["first"] + 1 < row["encoder_change"]
        assert study.diff(a["delivered"], b["delivered"]) == [x*study.STEP for x in row["delta_ticks"]]


def test_next_change_precedes_update():
    records, _ = study.load()
    pair = records[2:4]
    # Replace the read after the fork. Neither fit may use it in its forecast.
    j = next(i for i, (x, y) in enumerate(zip(*(r["trace"] for r in pair)))
             if x["issued"] != y["issued"])
    x = pair[0]
    x["trace"] = x["trace"][:j+2]
    altered = dict(x, trace=x["trace"][:-1] + [dict(x["trace"][-1], measured=[0]*5, readout=None)])
    before, after = study.predict([x, altered])
    assert before[:j+1] == after[:j+1]
    assert before[-1]["q"] != after[-1]["q"]
    # Frozen impulse response has no direct feedthrough at the current command.
    for role in study.ROLES:
        for row in archive()["rows"]:
            if row["first"] is None:
                continue
            inputs = [[0]*3]*3
            for event in row[role]["intervals"]:
                expected = [(a+2*b+c)/4 for a, b, c in zip(*inputs)]
                assert event["prior"] == expected
                inputs = inputs[1:] + [event["u"]]


def test_coverage_and_exploratory_contrasts():
    d = archive()
    assert study.grade(d["rows"]) == d["scores"]
    assert study.contrasts(d["rows"]) == d["exploratory"]
    for role, count in zip(study.ROLES, (10, 11)):
        s = d["scores"][role]
        assert s["first"]["n"] == 11 and s["five"]["intervals"] == 55
        assert s["expiry"]["intervals"] == 5*count
        assert len(s["five"]["continuous"]["better"]) == 11
    assert d["exploratory"]["errors"]["fit"]["mae"] > d["exploratory"]["errors"]["prior"]["mae"]
