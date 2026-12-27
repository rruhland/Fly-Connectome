from scripts.continual import desk_deadline as d


def test_real_missing_retained_target_is_not_filled():
    pairs = dict(d.data.desk({}))
    assert "second" not in d.labels(pairs[52],True)
    assert "second" in d.labels(pairs[52],False)


def test_confirming_read_starts_lead_clock():
    rows = d.pair.read(d.RESULT)["groups"]["desk"]
    s = d.summary(rows,"kept",40)
    assert (s["pairs"],s["third"],s["long"])==(7,2,2)
    assert abs(s["lead"][2]-96.25)<1.e-7
    for r in rows:
        t = r["kept"]
        if "lead" in t:
            assert t["lead"]==t["second"]-t["lows"][0][1]


def test_change_requires_actual_command_or_sensor_departure():
    a, = d.pair.read(d.study.path(6,"online"))
    b, = d.pair.read(d.study.path(6,"base"))
    assert not any(d.changes(a,a).values())
    diff = d.changes(a,b)
    assert 0<diff["issued"]<diff["pitch"]<=diff["depth"]
    assert diff==d.pair.read(d.RESULT)["groups"]["fresh"][6]["base"]


def test_budget_never_uses_incomplete_desk_pair():
    s = d.pair.read(d.RESULT)["stresses"]
    for k in ("base","fixed"):
        assert len(s[k]["budget"])==7 and "52" not in s[k]["budget"]
    assert all(row[-1]==0 for t in s["base"]["budget"].values() for row in t.values())
    assert s["base"]["contact"][0]==[24,0,0,0]
    assert s["fixed"]["contact"][0]==[24,23,22,4]
