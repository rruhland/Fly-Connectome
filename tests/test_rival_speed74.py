"""Exercise exact court memoization without allocating a roster or starting GL."""
from collections import Counter
import gzip
import json
from pathlib import Path
from types import SimpleNamespace as Record

import numpy as np
import pytest

from scripts.continual import rival_speed74 as speed
from scripts.continual import rival_speed74_bench as bench

SOURCE = Path("artifacts/cl2063_rival_stride")


def test_lossless_rgb_and_bounded_lru():
    rgb = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)[::-1]
    images = speed.Images(1024)
    images.put(1, rgb)
    images.capacity = 2*images.size
    images.put(2, rgb)
    frame = images.get(1)
    assert frame.tobytes() == rgb.tobytes()
    frame[:] = 0
    images.put(3, rgb)
    assert images.get(2) is None
    assert images.get(1).tobytes() == rgb.tobytes()
    assert images.size <= images.capacity
    with pytest.raises(ValueError):
        images.put(4, rgb.astype(float))


def test_key_separates_bits_shape_and_type():
    a = np.array([0., 2.])
    assert len({speed.snapshot(v) for v in (a, a[:, None], a.astype(np.float32),
                                            np.array([-0., 2.]), np.nextafter(a, 3))}) == 5


def test_scene_changes_after_culling():
    xyz = np.zeros(3, np.float32)
    geom = Record(type=1, dataid=3, objtype=2, objid=4, category=2, matid=6, texid=3,
                  texuniform=0, texcoord=1, segid=3, size=xyz, pos=xyz.copy(), mat=np.eye(3),
                  rgba=np.ones(4), emission=.2, specular=.4, shininess=.1, reflectance=0.,
                  texrepeat=np.ones(2), label="", modelrbound=.05)
    scene = Record(enabletransform=False, nflex=0, nskin=0, framewidth=0, ngeom=1,
                   geoms=[geom], lights=[], nlight=0, camera=[], flags=np.zeros(10), stereo=2)
    boxes = np.zeros((2, 4), dtype=np.int32)
    key = speed.scene_key(scene, boxes)
    geom.pos[0] = -0.
    assert key != speed.scene_key(scene, boxes)
    geom.pos[0] = 0.
    boxes[0, 0] += 1
    assert key != speed.scene_key(scene, boxes)
    scene.nflex = 1
    with pytest.raises(ValueError):
        speed.scene_key(scene, boxes)


def test_rescue_isolation_and_fresh_inputs():
    counts = Counter()
    obj = Record(dt=.01, half_thickness=.003, solve=lambda q, n, u: (q.copy(), u.copy()))
    solve = speed.impacts(obj, counts)
    q, n, u = np.zeros((3, 3, 3))
    solve(q, n, u)[0][:] = 1
    assert not solve(q, n, u)[0].any()
    u[2, 1] = -0.
    solve(q, n, u)
    assert counts == {"impact_hit": 1, "impact_miss": 2}


def test_request_identity_counters_and_history():
    arena = Record(ball=np.zeros(3), velocity=np.ones(3), spin=np.zeros(3), _received_bounce=False,
                   table_half_width=.76, table_half_length=1.37, card={"seed": 123}, crossings={}, events=[])
    req = {"leg": 3}
    p = Record(arena=arena, target=np.zeros(4), requests=[req], guard_table=True, verify_approach=True,
               flight=Record(drag=.23, lift=.001), impact=Record(solve=None), qualified=[])
    guard = Record(candidates=0, checked=0, blocks=[])
    counts = Counter()

    def stock(*args, **kwargs):
        p.qualified = [arena.spin.copy()]
        req["new"] = [1]
        guard.blocks.append(dict(n=1))
        guard.candidates += 4
        guard.checked += 2
        return p.qualified[0], req["new"]

    p._plan = stock
    plan = speed.plans(p, guard, counts)
    inputs = p.target, np.ones(3), np.ones(3), .1
    first = plan(*inputs)
    first[0][:] = 12
    first[1].append(2)
    req.pop("new")
    second = plan(*inputs)
    assert req is p.requests[-1] and second[1] == req["new"] == [1]
    assert not second[0].any() and not p.qualified[0].any()
    assert (guard.candidates, guard.checked, len(guard.blocks)) == (8, 4, 2)
    req.pop("new")
    arena.spin[1] = np.nextafter(0., 1)
    assert plan(*inputs)[0][1] != 0
    req.pop("new")
    arena.events.append({"kind": "bounce"})
    plan(*inputs)
    assert counts == {"plan_hit": 1, "plan_miss": 3}


def test_public_perturbation():
    class Body:
        def step(self, receipt):
            return np.zeros(5)
    control = bench.changed(Body)()
    assert [control.step(r)[0] for r in (True, True, False, True, True)] == [0., 0., 0., .08, 0.]


def test_game_evidence_and_every_frame():
    data = json.loads((bench.OUT/"comparison.json").read_bytes())
    for path, digest in data["pins"].items():
        assert bench.base.sha(Path(path)) == digest
    profiled = json.loads((bench.OUT/"profile.json").read_bytes())
    assert data["protocol"] == profiled["protocol"] == bench.base.sha(bench.OUT/"PROTOCOL.md")
    trials = data["trials"]
    assert trials["initial"][0]["audit"]["rgb"] == profiled["rows"][0]["rgb"]
    for i, score in enumerate((10, 6)):
        tape = SOURCE/f"carry-{i}.json.gz"
        game = json.loads(gzip.decompress(tape.read_bytes()))
        audit = trials["initial"][i]["audit"]
        for key in ("initial", "fill", "warm", "repeat", "original"):
            row = trials[key][i]
            assert row["audit"] == audit
            assert row["identity"] == bench.base.identity(game)
            assert row["source"] == bench.base.sha(tape)
            assert row["score"] == score
            assert row["controls"] == sum(len(p["actions"]) for p in game["game"]["points"])
            calls = audit["calls"]
            assert row["images"] == calls["overhead"]
            assert row["controls"]*8 - 8*len(row["points"]) < calls["active"] <= row["controls"]*8
            if key in ("warm", "repeat"):
                for func in ("roi", "wide", "overhead", "plan"):
                    assert row["cache"][func+"_hit"] == calls[func]


def test_different_policy_branches():
    trials = json.loads((bench.OUT/"comparison.json").read_bytes())["trials"]
    original, first, repeated = (trials[k][0] for k in ("branch_original", "branch", "branch_repeat"))
    assert trials["initial"][0]["identity"] != first["identity"]
    assert first["identity"] == original["identity"] == repeated["identity"]
    assert first["audit"] == original["audit"] == repeated["audit"]
    assert first["first_change"] == 250
    assert first["cache"]["roi_miss"] > 0 and first["cache"]["roi_hit"] > 0


def test_isolated_recovery_impact_and_costs():
    from scripts.continual import rival_speed74_report as report
    fallback = json.loads((bench.OUT/"impact.json").read_bytes())
    for path, digest in fallback["pins"].items():
        assert bench.base.sha(Path(path)) == digest
    summary = json.loads((bench.OUT/"summary.json").read_bytes())
    assert summary == report.read()
    assert fallback["counts"] == {"impact_hit": 1, "impact_miss": 1}
    batch, = fallback["rows"]
    assert len(batch["stock_and_both_copies"]) == 5
    assert fallback["identity"] == bench.base.identity(json.loads(
        gzip.decompress((SOURCE/"carry-0.json.gz").read_bytes())))
