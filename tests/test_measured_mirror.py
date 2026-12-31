"""CL1950. Independent reference integration, timing and observation boundaries."""
from dataclasses import replace
import gzip
import json
import subprocess

import numpy as np
import pytest

from scripts.continual import measured_mirror as model
from scripts.continual import measured_mirror_score as score
from scripts.continual import measured_mirror_slide as slide


@pytest.fixture
def motion():
    return model.MeasuredMotion([0., .019, .066], [[0]*3, [1, 2, -3], [2, 0, 1]])


def test_interpolate_strict_knots_and_slopes(motion):
    for delay in (0., .008):
        np.testing.assert_array_equal(motion.at(motion.time_s, delay_s=delay), motion.pitch_deg)
    np.testing.assert_allclose(motion.at(.0095), [.5, 1., -1.5])
    np.testing.assert_allclose(motion.at(.0425), [1.5, 1., -1.])
    np.testing.assert_allclose(motion.at(.004, delay_s=.008), 0.)
    np.testing.assert_allclose(motion.velocity(.004, delay_s=.008), 0.)
    np.testing.assert_allclose(motion.velocity(.019)*.019, [1, 2, -3])
    np.testing.assert_allclose(motion.velocity(.020)*.047, [1, -2, 4])
    np.testing.assert_allclose(motion.velocity(.045, delay_s=.008)*.039, [1, -2, 4])


@pytest.mark.parametrize("t", [-.01, .06601, np.nan, float("inf")])
def test_no_extrapolation(motion, t):
    with pytest.raises(ValueError):
        motion.at(t)
    with pytest.raises(ValueError):
        motion.velocity([0, t])


@pytest.mark.parametrize("t,q", [
    ([0., 0.], np.zeros((2, 3))),
    ([0., .056], np.zeros((2, 3))),
    ([0., .035, .033], np.zeros((3, 3))),
    ([0., .033], [[0]*3, [0., np.nan, 0.]]),
    ([0., .033], np.ones((2, 3))),
    ([0., .033], np.zeros((2, 2))),
    ([0., .033], np.zeros((3, 3))),
    ([0.], np.zeros((1, 3))),
    ([.001, .033], np.zeros((2, 3))),
])
def test_no_incomplete_receipts(t, q):
    with pytest.raises(ValueError):
        model.MeasuredMotion(t, q)


def test_reading_copy_and_no_clamp(motion):
    q = np.zeros((2, 3))
    m = model.MeasuredMotion([0., .03], q)
    q[1] = 123.
    np.testing.assert_allclose(m.at(.03), 0.)
    with pytest.raises(ValueError):
        m.pitch_deg[1] = 0
    with pytest.raises(ValueError):
        motion.at(0., delay_s=.019)
    with pytest.raises(ValueError):
        motion.at(0., delay_s=-.001)
    with pytest.raises(ValueError):
        score.sample(q, np.array([.02, .03]), np.array([.01]))


def test_ballistic_and_edge():
    motion = model.MeasuredMotion(np.arange(16)/30, np.zeros((16, 3)))
    blade = model.blade_path(motion)
    for x in (0., .10):
        run = model.flight(blade, [x, 0., .20], [0., 0., 0.])
        z = .20-9.81*np.arange(41)*np.arange(1, 42)/(2*model.HZ**2)
        np.testing.assert_allclose(run.ball_m[:41, 2], z, rtol=0., atol=1.e-14)
        if x:
            assert run.end == "edge" and not run.hits
            assert run.time_s[-1] < .20
        else:
            h = run.hits[0]
            assert abs(h["speed"]) < 1.e-12 and abs(h["z"]-.026) < 1.e-6
            n = blade.frames[0].rotation[:, 2]
            outgoing = np.array(h["outgoing"])
            assert outgoing @ n == pytest.approx(.54*9.81*h["time"]*n[2])
            assert run.time_s[-1] <= motion.time_s[-1]
    with pytest.raises(ValueError):
        model.flight(blade, [0., 0., .01], [0., 0., 0.])
    with pytest.raises(ValueError):
        model.flight(blade, [0., 0., .20], [0., 0., 0.], friction=.2)


def test_approach_is_prefix_only():
    for _, f in score.images():
        j = f.approach()
        assert j[-1] < f.lows()[0]
        changed = f.xy.copy()
        changed[j[-1]+1:] = np.nan
        masked = replace(f, xy=changed)
        assert not masked.lows()
        np.testing.assert_array_equal(score.incoming(masked, 40, 1.), score.incoming(f, 40, 1.))
        changed[j[0]] = np.nan
        assert score.incoming(masked, 40, 1.) is None
        assert f.read_ms[j[-1]] >= f.stamp_ms[j[-1]]


def test_camera_chart_inverse():
    xy = np.array([[-2., 6.], [.5, 5.], [-.6, 3.2]])
    cam = score.lens()
    for scale in score.SCALES:
        xyz = score.unproject(xy, scale)
        np.testing.assert_allclose(xyz[:, 0], 0., atol=1.e-14)
        recovered = (cam.project(xyz)-cam.project(np.zeros(3)))*[1., -1.]/score.radius(scale)
        np.testing.assert_allclose(recovered, xy, atol=1.e-12)


def test_missing_projection_is_unscored():
    f = next(iter(dict(score.images()).values()))
    b = model.blade_path(model.MeasuredMotion([0., .03], np.zeros((2, 3))))
    r = score.compare(f, score.incoming(f, 40, 1.), b, 40, 1., .54)
    assert r["observed"] > 0 and r["covered"] == 0
    assert r["mae_r"] == [None, None] and r["offset_r"] is None and not r["joint"]


def test_unchanged_commands_and_holds():
    rows = list(score.motors())
    assert len(rows) == 18
    for r in rows:
        m = r.motion
        np.testing.assert_array_equal(m.at(m.time_s), m.pitch_deg)
        np.testing.assert_array_equal(r.replay("target").pitch_deg[1:], r.requested[:-1])
        np.testing.assert_array_equal(r.replay("still").pitch_deg, 0.)
        assert r.replay("measured") is m
        for h in score.arm(r)["holds"]:
            i = h["read"]
            assert 0 < i < len(m.time_s)-1
            np.testing.assert_array_equal(r.requested[i-1], r.requested[i])
            assert h["pitch_motion"] == np.any(m.pitch_deg[i+1] != m.pitch_deg[i])
    a = score.arm_summary([score.arm(r) for r in rows])
    assert a["samples"] == 413
    assert a["controls"]["measured"]["pooled_mae"] < 1
    assert a["retained_profile"]["n"] == 101
    assert a["late_holds"]["n"] == 52


def test_saved_coverage_scores_and_lesson():
    report, grid, _ = slide.inputs()
    assert len(grid) == 8*4*162
    assert sum(s["marks"] for s in report["windows"]) == 225
    for role in score.MOTIONS:
        rows = [dict(r, spec=tuple(r["spec"])) for r in grid if r["role"] == role]
        assert len(set((r["id"], r["spec"]) for r in rows)) == 8*162
        assert score.dumps(score.summarize(rows)) == score.dumps(report["scores"][role])
        if role == "measured":
            assert score.dumps(score.learn(rows)) == score.dumps(report["lesson"])
            # The final evaluation trajectory cannot change any model selection.
            changed = [dict(r, joint=not r["joint"]) if r["id"] == 58 else r for r in rows]
            for k, result in score.learn(changed).items():
                picked = [list(s) for i, s, y in result["selected"]]
                assert picked == [s for i, s, y in report["lesson"][k]["selected"]]


def test_slide_preserves_matched_first_impact():
    data = json.loads(gzip.decompress((score.ROOT / "slide.json.gz").read_bytes()))
    assert len(data["rows"]) == 576
    group = {}
    for r in data["rows"]:
        key = r["id"], r["tilt"], r["age"], r["flex"]
        h = r.get("hits", [])
        group.setdefault(key, {})[r["spin"]] = tuple(h[0][k] for k in ("time", "radius", "speed")) if h else None
    assert len(group) == 144
    for variants in group.values():
        assert len(variants) == 4 and len(set(variants.values())) == 1


# Independent path from milliseconds and measured degrees through the JS body and
# collision code. It receives the initial state but no Python interpolants or hits.
REFERENCE = r"""
const {ready,advance,pose} = require("./scripts/continual/delayed_contacts.cjs");
const records = JSON.parse(require("node:fs").readFileSync(0,"utf8"));
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const origin=pose(ready).slice(0,3);
function one({ms,q,incoming}){
  const angles=x=>add(ready,[0,...x.map(v=>v*Math.PI/180),0]);
  const at=m=>{
    let j=1;
    while(ms[j]<m && j<ms.length-1) j++;
    let f=(m-ms[j-1])/(ms[j]-ms[j-1]);
    return angles(q[j].map((x,i)=>q[j-1][i]+f*(x-q[j-1][i])));
  };
  const fk=q.map(x=>pose(angles(x)).map((y,k)=>y-(origin[k]||0)));
  if(!incoming) return {fk};
  let world={contacts:[],p:add(origin,incoming[0]),v:incoming[1],elasticity:.54};
  for(let i=0; i*1000/30 < ms.at(-1) && !world.end && world.contacts.length<2; i++){
    let path=[];
    for(let j=1; j<=20; j++){
      const t=(i+j/20)*1000/30;
      if (t>ms.at(-1)) break;
      path.push({fraction:j/20,pose:pose(at(t)),gravity:true});
    }
    if(!path.length) break;
    advance(world,at(i*1000/30),at((i+path.length/20)*1000/30),i,path);
  }
  const hits=world.contacts.slice(0,2).map(h=>[h.ms,h.z-origin[2],h.radius,h.speed,...h.outgoing]);
  return {fk,hits};
}
process.stdout.write(JSON.stringify(records.map(one)));
"""


def test_independent_forward_model_and_native_js_contacts():
    score.pins()
    streams = dict(score.images())
    cases, actors = [], list(score.motors())
    for r in actors:
        state = score.incoming(streams[r.key], 40, 1.) if r.key in streams else None
        cases.append(dict(ms=r.motion.time_s*1000, q=r.motion.pitch_deg, incoming=state))
    replay = subprocess.check_output(["node", "-e", REFERENCE], input=score.dumps(cases))
    checked = []
    for r, c, ref in zip(actors, cases, json.loads(replay), strict=True):
        fk = np.column_stack(model.kinematics(r.motion.pitch_deg))
        np.testing.assert_allclose(ref["fk"], fk, atol=2.e-14, rtol=0.)
        if c["incoming"] is None:
            continue
        run = model.flight(model.blade_path(r.motion), *c["incoming"])
        hits = [[h["time"]*1000, h["z"], h["radius"], h["speed"], *h["outgoing"]]
                for h in run.hits[:2]]
        np.testing.assert_allclose(ref["hits"], hits, atol=1.e-9, rtol=0.)
        checked.append(len(hits))
    assert len(checked) == 8 and sum(checked) == 15
