"""CL1906. Independent command and collision check on selected responsive re-renders."""
from pathlib import Path

import numpy as np

from . import travel_share_camera as camera, repeat_damping_score as src
from .travel_share_camera import ROOT, exp, replay
from .travel_share_score import feasible

RESULT = ROOT/"responsive.json.gz"
ROLE = "share_EW"


def common_prefix(a, b):
    assert a["prefix"] == b["prefix"] and a["release_z"] == b["release_z"]
    first = None
    optical = None
    for t, (s, r) in enumerate(zip(a["trace"], b["trace"], strict=True)):
        if first is None:
            for k in ("obs", "measured", "encoder", "started"):
                assert s[k] == r[k]
            if s["issued"] != r["issued"]:
                first = t-16
        if optical is None and s["obs"] != r["obs"]:
            optical = t-16
    return first, optical


def confirm(i, law, files, constants, fit, play, sim, ref):
    with camera.configured(i, law):
        proof = exp.path(i, law).with_name(f"impulse-{i}.json.gz")
        files.append(proof)
        impulses = src.pair.read(proof)["impulses"]
        r, receipt, _, state = src.source.old.verify(i, exp.fresh.mode(i), files)
        assert not receipt["removed"] and r["seed"] == exp.FIRST+i
        assert len(impulses) == len(r["contacts"])
        if i < 24:
            p = src.source.old.mechanics(i, r, constants)
            e = src.source.bench.prepare(i, r, p, state, src.study.law("online"), fit)
            e["setup"] = src.pair.fit.law.calibration(law, .62, 2., 0.)
    original = exp.path(i, law)
    files.append(original)
    film, = src.pair.read(original)
    first, optical = common_prefix(film, r)
    row = dict(i=i, seed=r["seed"], law=law, receipt=receipt, first=first, optical=optical)
    if i >= 24:
        assert first is None and r["level"] is None and not any(t["started"] for t in r["trace"])
        return row
    assert ref["seed"] == r["seed"] and ref["law"] == law and ref["carry"][ROLE]["first"] == first
    assert e["r"]["start"] == ref["start"]
    u, q, _ = replay.issue(play, e, "carry")
    src.pair.common.validate(e, u)
    j = replay.actor.ROLES.index(ROLE)
    np.testing.assert_array_equal(u[j], e["tape"])
    np.testing.assert_allclose(q[j], [t["measured"][1:4] for t in r["trace"][16:]], atol=1.e-8, rtol=0)
    h = sim(p, u[j:j+1], e["setup"])[0]
    hits = h[h[:,3]>0,:5]
    np.testing.assert_allclose(hits, np.array(e["r"]["expected"]).reshape(-1, 5), atol=1.e-7, rtol=0)
    outcomes = src.pair.common.grade(sim, e, u[j:j+1])[:,:,0]
    for index, mm in enumerate((45, 50)):
        assert outcomes[index,6] == src.source.old.check.count(r, mm)
    # Common observation interval. Tail always starts at each actual expiry.
    stop = min(e["stop"], ref["stop"])
    items = []
    for recording, end, grades in ((film, ref["stop"], ref["carry"]["base"]["grades"]),
                                    (r, e["stop"], outcomes)):
        tape = np.asarray([t["issued"] for t in recording["trace"][16:]])/(360./4096.)
        assert end < len(tape) and np.all(tape[end:] == tape[end-1])
        cmd = np.pad(tape, ((0, max(0, end+15-len(tape))), (0, 0)), mode="edge")
        measured = src.motion_alternative.measured(p, cmd)
        np.testing.assert_allclose(measured[:len(tape)], [t["measured"] for t in recording["trace"][16:]],
                                   atol=1.e-8, rtol=0)
        motion = src.earlier.mechanical.prior.verifier.quality.movement(
            tape, measured[:len(tape),1:4], ref["start"], stop, recording)
        tail = np.linalg.norm(np.diff(measured[end:end+16], axis=0), axis=1).sum()
        items.append(dict(grades=grades, motion=motion, complete=tail, end=end))
    row.update(base=items[0], own=items[1], fixed_images=ref["carry"][ROLE]["grades"],
               eligible=feasible(*items), hits=hits)
    return row


def main():
    files = [camera.PLAN, camera.SCRIPT, replay.RESULT, Path(__file__), Path(camera.__file__),
             Path(replay.__file__), *src.inputs()]
    constants = src.source.old.archive.sim.constants()
    fit = src.source.bench.governor.screen.weights()
    prior = src.pair.read(replay.RESULT)["rows"]
    rows = []
    with src.pair.runtime() as (play, sim):
        for i in camera.INDICES:
            for k, law in enumerate(exp.LAWS):
                ref = prior[2*i+k] if i < 24 else None
                row = confirm(i, law, files, constants, fit, play, sim, ref)
                rows.append(row)
                print(i, law, round(src.pair.cpu(), 2), row.get("eligible"), flush=True)
    src.sessions.base.write(RESULT, dict(rows=rows, pins=src.films.src.pins(files), cpu=src.pair.cpu(),
                                        generation=sum(r["receipt"]["cpu"] for r in rows)))


if __name__ == "__main__":
    main()
