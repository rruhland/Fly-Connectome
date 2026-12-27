import pytest
from scripts.continual import release_coverage as m
from scripts.continual import release_coverage_score as score


def test_isolated_height_change():
    for i in range(28):
        a = m.profile(i)
        for h in m.HEIGHTS:
            b = m.condition(i,h)
            assert (a[0],a[2:])==(b[0],b[2:])
            assert b[1]-a[1]==h


def test_paths_restored():
    f = m.study.ROOT
    with m.config(1,40):
        assert m.study.ROOT==m.ROOT/"40"
        assert m.study.profile(1)==m.condition(1,40)
    assert m.study.ROOT==f and m.study.profile is m.profile


def test_all_preparations_identical():
    data = m.pair.read(score.RESULT)
    assert len(data["rows"])==24 and len(data["holds"])==4
    for r in data["rows"]:
        for k in ("0","40","80"):
            a = r[k]
            assert a["same_ready"]
            assert 1000*(a["height"]-r["0"]["height"])==pytest.approx(int(k))
            assert a["n"]==a["phases"][6]
            assert a["floor"]==min(a["phases"])
            assert a["frame"]["both"]<=a["frame"]["visible"]<=a["frame"]["held"]


def test_coverage_by_activation():
    data = m.pair.read(score.RESULT)
    for k,count in zip(("0","40","80"),(22,21,14),strict=True):
        assert sum(r[k]["onset"] is not None for r in data["rows"])==count
    blind = [r for r in data["rows"] if not r["80"]["frame"]["both"]]
    assert len(blind)==8 and all(r["80"]["onset"] is None for r in blind)
    assert all(r["0"]["onset"] is not None for r in blind)
