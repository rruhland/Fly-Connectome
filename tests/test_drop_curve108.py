"""CL2108 passive camera evidence, independent limits and archive checks."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from math import log
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from scripts.continual import drop_curve108 as core, drop_curve108_guard as guard


ROOT = Path("artifacts/cl2108_drop_curve")
APP = ROOT/"passive-rebound.pyz"


@pytest.fixture
def drops():
    with zipfile.ZipFile(APP) as app:
        return json.loads(app.read("demo.json"))["speed"]


def test_isolated_numeric_copies_and_demo(tmp_path,drops):
    local = shutil.copyfile(APP,tmp_path/APP.name)
    args = [sys.executable,"-I","-S","-B",local]
    demo = subprocess.check_output([*args,"--demo"],cwd=tmp_path)
    assert json.loads(demo)==json.loads((ROOT/"demo.json").read_bytes())
    files = []
    for i,sample in enumerate(drops):
        f = tmp_path/f"{i}.json"
        f.write_text(json.dumps(sample))
        files.append(f)
    result = subprocess.check_output([*args,*files],cwd=tmp_path)
    assert str(tmp_path).encode() not in result
    result = json.loads(result)
    assert result==guard.review(drops)
    assert result["summary"]["counts"]==[4,4,4]
    assert result["summary"]["sensitivity"][0]>.015
    assert result["summary"]["ideal_8_read_mm_s"]["estimate"]==pytest.approx(244.52,abs=.02)


def test_archive_sources_are_exact():
    with zipfile.ZipFile(APP) as app:
        names = ("drop_curve108","desk_marks","rebound_pair","__main__")
        assert set(app.namelist())=={"demo.json",*(s+".py" for s in names)}
        for k in names:
            path = Path("scripts/continual")/(("drop_curve108_guard" if k=="__main__" else k)+".py")
            assert app.read(k+".py")==path.read_bytes()


def test_untrusted_type_and_duplicate_key(tmp_path):
    p = tmp_path/"x.json"
    p.write_bytes(b'{"rows":[],"rows":[]}')
    with pytest.raises(ValueError,match="Duplicate"):
        core.parse(p)
    link = tmp_path/"link.avi"
    try:
        link.symlink_to(p)
    except OSError:
        pytest.skip("No symbolic links on this filesystem")
    with pytest.raises(ValueError,match="regular local"):
        core.parse(link)
    with pytest.raises(ValueError):
        core.parse(Path("http:/example.invalid/clip.avi"))


@pytest.mark.parametrize("fault",["active","future","nan","interval_fault","moved","no_ball"])
def test_no_chronology_or_support_bypass(drops,fault):
    d = drops[0]
    assert core.assess(d)["status"]=="review"
    row = next(r for r in d["rows"] if all(x is not None for x in r["marks"][:2]))
    if fault=="future":
        row["sampled"] = row["stamp"]-.002
    elif fault=="nan":
        row["marks"][1][1] = float("nan")
    elif fault=="moved":
        row["marks"][0][1] += 10
    elif fault=="no_ball":
        for r in d["rows"]:
            r["marks"][1] = None
    else:
        d[fault] = False
    assert core.assess(d)["status"]!="review"


def test_repeated_and_overlapping_observations(drops):
    shifted = deepcopy(drops[0])
    for r in shifted["rows"]:
        r["sampled"] += 41.
        r["stamp"] += 41.
    cropped = dict(drops[0],rows=drops[0]["rows"][:-1])
    result = guard.review([drops[0],drops[0],shifted,cropped])
    assert result["summary"]["accepted"]==1
    assert all(r["status"]=="duplicate observation" for r in result["rows"][1:])


def test_guard_suppresses_spurious_depth_and_missing_knot(drops):
    limited = guard.review([v for i,v in enumerate(drops) if i%3!=1])
    assert "ideal_8_read_mm_s" not in limited["summary"]
    assert "slow_minus_fast" in limited["summary"]
    for sample in drops[2::3]:
        result = core.assess(sample)
        tp = result["peak_s"]+sample["rows"][0]["stamp"]
        for r in sample["rows"]:
            if abs(r["stamp"]-tp)<.05 and r["marks"][1] is not None:
                r["marks"][1][2] *= 1.14
    assert "slow_minus_fast" in core.review(drops)["summary"]
    out = guard.review(drops)["summary"]
    assert "apparent size" in out["status"]
    assert "slow_minus_fast" not in out and "ideal_8_read_mm_s" not in out


def test_drag_inverse_and_demand_shape_bound():
    h,a,k = .13,.05,.145
    u,w = core.speeds(h+.02,a+.02,drag=k)
    assert -log(1.-u*u*k/core.G)/(2*k)==pytest.approx(h)
    assert log(1.+w*w*k/core.G)/(2*k)==pytest.approx(a)
    response = [(v,.63*v) for v in (1.25,1.6,2.)]
    expected = core.TARGET*(1-.63)/(1+.63)*1000
    assert core.demand(response)==pytest.approx(expected)
    lo,hi = core.monotone(response)
    assert lo<=expected<=hi
    assert core.demand(response[:2]) is None
    assert core.demand([(1.,.8),(1.3,.65),(2.,1.2)]) is None


def test_readable_pinned_results():
    root = json.loads((ROOT/"summary.json").read_bytes())
    for name,digest in root["pins"].items():
        assert sha256(Path(name).read_bytes()).hexdigest()==digest
    a = root["results"]
    assert root["public"]["maximum"]==dict(peak_mm_s=206,near_mm_s=164,near_high_mm_s=173)
    assert a["avi"]["constant"]["status"]=="unresolved"
    assert a["avi"]["speed"]["status"]=="higher retention at lower speed"
    assert a["depth_proxy"]["guarded"]["both"]["positive"]==16
    assert sum(a["depth_proxy"]["original"][k]["positive"] for k in ("v21","v-21"))==16
    assert sum(a["depth_proxy"]["guarded"][k]["compared"] for k in ("v21","v-21"))==0
    with gzip.open(ROOT/"comparisons.json.gz") as f:
        answers = json.load(f)["answers"]
    for key,n in (("proxy",180),("mjpg",24),("depth_proxy",160),("depth_mjpg",16)):
        assert len(answers[key])==n
        assert all(r["guarded"]["offered"]==15 for r in answers[key])


def test_constant_motion_limit_and_simultaneous_clearance():
    from scripts.continual import drop_curve108_stroke as model
    v = .12
    points = [(i*.03,v*i*.03) for i in range(16)]
    assert model.required(points,.012) is None
    p = model.required(points,.1)
    # When the surface never stops rising, all its speed cancels in the gap.
    assert p["required_outgoing"]==pytest.approx((2*model.G*.045)**.5)
    assert p["closing"]==pytest.approx(model.V+v)
    assert model.evaluate(p,[(1.,.7),(1.3,.9)])["status"]=="unbracketed closing speed"
    p["up"] = .05
    assert model.evaluate(p,[])["status"]=="insufficient upward speed"


def test_public_lift_example_without_repository(tmp_path):
    from scripts.continual import drop_curve108_stroke as model
    files = [shutil.copy(path,tmp_path)
             for path in (model.__file__,ROOT/"demo.json",ROOT/"lift_windows.json")]
    data = json.loads(subprocess.check_output([sys.executable,"-I","-S","-B",*files],cwd=tmp_path))
    assert data==json.loads((ROOT/"lift_demo.json").read_bytes())
    rows = data["simulated"]
    assert rows["constant"]["counts"]["0"]["linear"]==0
    assert rows["speed"]["counts"]["0"]["linear"]==4
    assert rows["speed"]["rows"]["52"]["0"]["margin_mm_s"]==pytest.approx(85.87,abs=.01)
    assert rows["constant"]["rows"]["52"]["0"]["margin_mm_s"]==pytest.approx(-17.21,abs=.01)


def test_all_rendered_and_projected_truth_is_passive():
    for name in ("proxy","mjpg","json_depth_proxy","json_depth_mjpg"):
        with gzip.open(ROOT/(name+".json.gz")) as f:
            groups = json.load(f)["groups"]
        for group in groups:
            hits = group["hits"] if "hits" in group else [r["hit"] for r in group["rows"]]
            if group["spec"]["test"] in ("miss","hold"):
                assert not any(hits)
            else:
                assert all(h and h[0]==0 and h[5]>.5 for h in hits)
