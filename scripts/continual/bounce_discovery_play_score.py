"""CL1812. Rebuild pitch from public camera forecasts and measured joint history."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from . import bounce_discovery_play as study
from . import bounce_discovery_score as screen
from .bounce_discovery_score import data, learn, motor, prior
from .bounce_discovery_play import old, trial, ROOT

NAMES = dict(prior="ordinary", active="individual", average="average", frozen="individual_fixed")


def reconstruct(i, mode, row, state, p, fitted, play, sim):
    e = data.engine.example(i, row, p, mode)
    x = data.fit.baseline(e)
    switch, clock = motor.clock(e["frames"])
    start, stop = e["r"]["start"], e["stop"]
    enabled = mode != "prior" and switch is not None
    if enabled:
        taps = state[:24].reshape(3, 8)
        if mode == "average":
            taps = np.array(fitted["generic"])
        elif mode == "active":
            encoder = np.array([t["encoder"] for t in e["frames"][:switch+1]])
            taps = motor.response(state, e["tape"][start-1:start+switch, 1:4], encoder)
        name = "average" if mode == "average" else "individual"
        inputs = motor.controls(x, switch, motor.design(clock, taps), [fitted[name]["weights"]])
    else:
        inputs = x[None]
    memory = state[None].copy()
    u, q = play(p, e, inputs, memory, learning="fixed" if mode == "frozen" else "carry", detail=True)
    if mode == "frozen":
        np.testing.assert_array_equal(memory[0], state)
    data.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"], err_msg=str((i, mode)))
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in row["trace"][16:]], rtol=0., atol=1e-8)
    for j, t in enumerate(e["frames"]):
        k = start + j
        np.testing.assert_array_equal(q[0, k, 6:9], t["encoder"])
        body = q[0, k, 3:6]
        np.testing.assert_allclose(body, t["rateReadout"]["body"], rtol=0., atol=1e-9)
        if not enabled or j < switch:
            assert not t.get("discovery") and not t.get("driveChange")
            continue
        proof = t["discovery"]
        np.testing.assert_allclose(proof["taps"], taps, rtol=0., atol=1e-9)
        np.testing.assert_allclose([proof["phase"], proof["period"]], clock[j-switch, :2], rtol=0., atol=1e-9)
        d = inputs[0, j]-x[j]
        ref = u[0, k-1, 1:4] - e["origin"]
        velocity = u[0, k-1, 1:4] - u[0, k-2, 1:4]
        pos = q[0, k, 6:9] / motor.STEP
        last = q[0, k-1, 6:9] / motor.STEP
        rate = (d[2::11] + d[3::11]*np.clip((body-.45)/.32, -1.5, 1.5)
                + d[4::11]*ref/24 + d[5::11]*velocity/8 + d[6::11]*(ref-ref.mean())/8
                + d[7::11]*np.clip((ref+e["origin"]-pos)/16, -2, 2) + d[8::11]*(pos-last)/8)
        np.testing.assert_allclose(rate, t["driveChange"], rtol=0., atol=1e-9)
    slot, = screen.info(sim, e, row, u, q)
    contacts = slot["contacts"]
    np.testing.assert_allclose(contacts[contacts[:, 3] > 0], np.array(e["r"]["expected"]).reshape(-1, 5),
                               rtol=0., atol=1e-7)
    assert slot["hits"] == old.check.count(row, 45) and slot["high"] == old.check.count(row, 50)
    slot.update(onset=start, stop=stop, deadline=e["deadline"], decisions=len(e["frames"]),
                switch=switch, end=row["end"])
    return slot


def one(i, files, constants, fitted, play, sim):
    group = trial.group(i)
    batch, ends, states, proof = {}, {}, {}, {}
    for mode in study.MODES if i < 24 else ("select",):
        with study.config(mode):
            row, proof[mode], ends[mode], states[mode] = old.verify(i, mode, files)
        batch[mode] = [row]
    if i >= 24:
        assert row["level"] is None and not any(t["started"] or t.get("driveChange") for t in row["trace"])
        return dict(seed=row["seed"], level=None, proof=proof)
    ref = batch["prior"][0]
    with study.config("prior"):
        p = old.mechanics(i, ref, constants)
        with trial.config(i):
            checks, = old.check.compare(group, batch, ends)
    slots = {}
    for mode, name in NAMES.items():
        row, = batch[mode]
        assert all(ref[k] == row[k] for k in ("warm", "idle", "prefix", "local_body"))
        slots[name] = reconstruct(i, mode, row, states[mode], p, fitted, play, sim)
    base = slots["ordinary"]
    latest = min(slot["stop"] for slot in slots.values())
    for mode, name in NAMES.items():
        slot = slots[name]
        assert base["onset"] == slot["onset"]
        changed = np.flatnonzero((slot["issued"] != base["issued"]).any(1))
        slot["first"] = int(changed[0]) if len(changed) else None
        if mode != "frozen":
            assert base["switch"] == slot["switch"]
            if len(changed):
                assert slot["switch"] is not None and changed[0] >= slot["onset"] + slot["switch"]
        if len(changed):
            assert all(a["obs"] == b["obs"] for a, b in
                       zip(ref["trace"][:17+changed[0]], batch[mode][0]["trace"][:17+changed[0]], strict=True))
        slot["matched"] = prior.movement(slot["issued"], slot["measured"], slot["onset"], latest, batch[mode][0])
    return dict(seed=ref["seed"], level=ref["level"], group=group, offer=0, proof=proof, checks=checks,
                switch=base["switch"], slots=slots)


def main(n, wait=False):
    files = [*study.inputs(), Path(__file__), Path(screen.__file__), Path(prior.__file__),
             Path(prior.motion_quality.__file__), Path(data.__file__), Path(data.engine.__file__)]
    fit = json.loads(study.FIT.read_bytes())
    assert data.pins(map(Path, fit["pins"])) == fit["pins"]
    constants = old.archive.sim.constants()
    with data.engine.runtime() as (play, sim):
        rows = []
        for i in study.INDICES[:n]:
            if wait:
                last = study.MODES[-1] if i < 24 else "select"
                due = time.monotonic() + 120
                path = ROOT / f"cost-{last}-{i}.json"
                while not (path.exists() and path.read_bytes().endswith(b"\n")):
                    if time.monotonic() > due:
                        raise TimeoutError(path)
                    time.sleep(1)
            row = one(i, files, constants, fit, play, sim)
            rows.append(row)
            print(i, data.cpu(), [s["hits"] for s in row.get("slots", {}).values()], flush=True)
    if n != len(study.INDICES):
        return
    live = rows[:20]
    matched = [dict(r, slots={k: dict(s, motion=s["matched"]) for k, s in r["slots"].items()}) for r in live]
    full = screen.groups(live)
    paired = screen.groups(matched)
    screen.show("full", full["all"])
    screen.show("matched", paired["all"])
    cost = sum(v["cpu"] for row in rows for v in row["proof"].values())
    learn.save("play.json.gz", files, rows=rows, full=full, matched=paired, generation_cpu=cost)


if __name__ == "__main__":
    pending = "--pending" in sys.argv
    main(len(study.INDICES) if pending or len(sys.argv) == 1 else int(sys.argv[1]), pending)
