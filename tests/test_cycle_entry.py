import pytest

from scripts.continual import cycle_entry_score as review
from scripts.continual.cycle_entry import entry, pair, donor, folder, mode, visits, MOTOR


def report():
    return pair.read(review.RESULT)


def test_panel_sizes_and_holds():
    data = report()
    assert len(data["holds"])==4 and len(data["rows"])==96
    assert len({r["seed"] for r in data["holds"]+data["rows"]})==100
    assert sum(mode(k,i)=="active" for k,i in visits())==96
    assert all(not h["proof"]["removed"] for h in data["holds"])


def test_no_entry_no_action():
    rows = report()["rows"]
    skipped = [r for r in rows if r["entry"] is None]
    assert len(skipped)==49
    for r in skipped:
        assert r["join"]==r["landing"] and r["first"] is None


def test_common_prefix_oracle():
    for r in report()["rows"]:
        if r["entry"] is None:
            continue
        panel,i = r["panel"],r["i"]
        a, = pair.read(donor(panel,i))
        b, = pair.read(folder(panel,i)/f"active-{i%24}.json.gz")
        assert entry(a)==entry(b)==r["entry"]
        assert review.first(a,b)==r["first"]>=entry(a)
        assert not r["proof"]["removed"]


def test_modified_prefix_would_fail():
    a, = pair.read(donor("original",4))
    b, = pair.read(folder("original",4)/"active-4.json.gz")
    b["trace"][15+entry(b)]["encoder"][0] += .1
    with pytest.raises(AssertionError):
        review.first(a,b)


def test_first_interval_too_short_cannot_restart():
    def item(duration):
        return dict(choice=dict(ratio=.8,originalH=-1),
                    effect=dict(n=1,ratio=.8,request=dict(time=1.,incoming=-duration*9.81/60)),
                    obs=dict(now=.51))
    assert MOTOR.clock([item(7.99),item(11)])[0] is None
    assert MOTOR.clock([item(8.01)])[0]==0


@pytest.mark.parametrize("role,total,opened,low",[
    ("landing",150,86,141),("governed",156,83,134),("join",162,86,144)])
def test_shift_and_nominal(role,total,opened,low):
    data = report()
    stats = data["stats"]["all"][role]
    records = [r[role] for r in data["rows"]]
    assert sum(r["phases"][6] for r in records)==stats["n"]==total
    assert sum(min(r["phases"]) for r in records)==stats["floor"]==low
    assert sum(r["n"]>0 for r in records)==stats["reach"][0]==opened
    assert all(len(r["phases"])==len(r["high_phases"])==13 for r in records)
