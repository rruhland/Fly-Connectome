import gzip
import json
import pytest

from scripts.continual import rebound_curve as model, rebound_curve_report as report


def test_no_information_or_bad_value():
    assert model.lesson([]) is None
    assert model.lesson([None]) is None
    assert model.lesson([[float("nan"),.6]]) is None
    assert set(model.Memory().predict().values())=={.60}


def test_level_and_contrast():
    m = model.Memory()
    for _ in range(4):
        m.update(model.lesson([[2.,.6],[1.,.75]]))
    assert m.predict()["carry"]==pytest.approx(.738,abs=.001)
    now = model.lesson([[2.,.54]])
    assert m.predict(now)["carry"]==pytest.approx(m.predict()["carry"]-.06)
    assert m.predict(now)["flat"]==.54
    assert m.predict(now)["reverse"]<.54


def test_order():
    rows = json.loads(gzip.decompress(report.RESULT.read_bytes()))["rows"]
    for records in rows.values():
        for r in records:
            if r["i"]%6==0:
                m = model.Memory()
            assert m.predict()==pytest.approx(r["prior"]) and m.predict(r["first"])==pytest.approx(r["now"])
            assert model.lesson(r["contacts"])==pytest.approx(r["lesson"])
            m.update(r["lesson"])
            assert model.slope(m.rows)==pytest.approx(r["learned"])


def test_common_histories():
    rows = json.loads(gzip.decompress(report.RESULT.read_bytes()))["rows"]
    for k in ("constant","speed"):
        for i,r in enumerate(rows[k+"_first"]):
            other = "constant" if k=="speed" else "speed"
            src = rows[other if i%6 in (2,3) else k][i]
            assert r["seed"]==src["seed"] and r["lesson"]==src["lesson"]
    assert sum(r["lead"] is not None and r["lead"]>0 for r in rows["rehearsal"])==22
