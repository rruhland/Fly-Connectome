"""CL1818. Validate each independent camera run and reissue all pitch writes."""
from pathlib import Path
import sys
import time

import numpy as np

from . import cycle_reserve_play as study, cycle_reserve_screen as screen
from .cycle_reserve_screen import ROOT, fit, data, motor, historical, prior
from .cycle_reserve_play import old, trial
from . import shaft_learning


def delivered(row):
    """Reconstruct CL956's velocity correction before sending each public view."""
    learner = shaft_learning.Steering("broad", row["prefix"]["origin"])
    frames = []
    for t in row["trace"]:
        obs = t["obs"]
        v = obs.get("shaft")
        c = learner.coefficient()
        np.testing.assert_allclose(c, t["steering"]["coefficient"], rtol=0., atol=1.e-9)
        if v:
            obs = dict(obs, shaft=dict(v, vy=v["vy"]+c*v["y"]))
        frames.append(dict(t, obs=obs))
        lesson = learner.update(t["encoder"], v, t["effect"], t.get("readout"),
                                t["started"] and not t["stopped"])
        assert lesson == t["steering"]["lesson"]
    return frames


def verify_features(inputs, e, row, u, q, start, switch, clock, steer, taps):
    for j, t in enumerate(e["frames"]):
        k = start+j
        np.testing.assert_array_equal(q[k, 6:9], t["encoder"])
        body = q[k, 3:6]
        np.testing.assert_allclose(body, t["rateReadout"]["body"], rtol=0., atol=1.e-9)
        if clock is None or j < switch:
            assert not t.get("discovery") and not t.get("reserve") and not t.get("driveChange")
            continue
        proof = t["discovery"]
        np.testing.assert_allclose(proof["taps"], taps, rtol=0., atol=1.e-9)
        np.testing.assert_allclose([proof["phase"], proof["period"]], clock[j-switch, :2], rtol=0., atol=1.e-9)
        if steer is not None:
            np.testing.assert_allclose(t["reserve"]["signal"], steer[j-switch], rtol=0., atol=1.e-9)
        else:
            assert not t.get("reserve")
        ref = u[k-1, 1:4] - e["origin"]
        velocity = u[k-1, 1:4] - u[k-2, 1:4]
        pos = q[k, 6:9] / motor.rate.STEP
        last = q[k-1, 6:9] / motor.rate.STEP
        f = np.stack([np.ones(3), np.clip((body-.45)/.32, -1.5, 1.5), ref/24, velocity/8,
                      (ref-ref.mean())/8, np.clip((ref+e["origin"]-pos)/16, -2, 2), (pos-last)/8], axis=1)
        raw = (inputs[j, 2:].reshape(3, 11)[:, :7]*f).sum(axis=1)
        np.testing.assert_allclose(raw, proof["raw"], rtol=0., atol=1.e-9)
        baseline = (e["x0"][j, 2:].reshape(3, 11)[:, :7]*f).sum(axis=1)
        np.testing.assert_allclose(raw-baseline, t["driveChange"], rtol=0., atol=1.e-9)


def reconstruct(i, mode, row, state, p, fitted, play, sim):
    e = data.engine.example(i, row, p, mode)
    e["x0"] = data.fit.baseline(e)
    receipts = delivered(row)[16:]
    frames = receipts[e["r"]["start"]:e["stop"]] if e["r"]["start"] is not None else []
    assert len(frames) == len(e["frames"])
    inputs, switch, clock, steer = screen.control(e["x0"], frames,
                                                    "ordinary" if mode == "prior" else mode, fitted)
    start, stop = e["r"]["start"], e["stop"]
    memory = state[None].copy()
    learning = "fixed" if mode == "frozen" else "carry"
    u, q = play(p, e, inputs[None], memory, learning=learning, detail=True)
    if mode == "frozen":
        np.testing.assert_array_equal(memory[0], state)
    data.common.validate(e, u)
    np.testing.assert_array_equal(u[0], e["tape"], err_msg=str((i, mode)))
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in row["trace"][16:]], rtol=0., atol=1.e-8)
    verify_features(inputs, e, row, u[0], q[0], start, switch, clock, steer, fitted["taps"])
    slot, = historical.info(sim, e, row, u, q)
    contacts = slot["contacts"]
    np.testing.assert_allclose(contacts[contacts[:, 3] > 0], np.array(e["r"]["expected"]).reshape(-1, 5),
                               rtol=0., atol=1.e-7)
    screen.lateral(slot, sim(p, u, e["setup"])[0])
    np.testing.assert_allclose(slot["lateral"][:, 1], [c["outgoing"][1] for c in row["contacts"]],
                               rtol=0., atol=1.e-7)
    assert slot["hits"] == old.check.count(row, 45) and slot["high"] == old.check.count(row, 50)
    slot.update(onset=start, stop=stop, deadline=e["deadline"], decisions=len(e["frames"]),
                switch=switch, end=row["end"], steering=steer, clock=clock)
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
    for mode in study.MODES:
        row, = batch[mode]
        assert all(ref[k] == row[k] for k in ("warm", "idle", "prefix", "local_body"))
        name = "ordinary" if mode == "prior" else mode
        slots[name] = reconstruct(i, mode, row, states[mode], p, fitted, play, sim)
    base = slots["ordinary"]
    latest = min(slot["stop"] for slot in slots.values())
    for mode in study.MODES:
        slot = slots["ordinary" if mode == "prior" else mode]
        assert base["onset"] == slot["onset"]
        j = slot["first"] = screen.first(slot["issued"], base["issued"])
        if mode != "frozen":
            assert base["switch"] == slot["switch"]
            if j is not None:
                assert slot["switch"] is not None and j >= slot["onset"] + slot["switch"]
        for role, other in (("prior", base), ("active", slots["active"])):
            k = screen.first(slot["issued"], other["issued"])
            cut = 17+k if k is not None else len(ref["trace"])
            assert all(a["obs"] == b["obs"] for a, b in
                       zip(batch[role][0]["trace"][:cut], batch[mode][0]["trace"][:cut], strict=True))
        slot["matched"] = prior.movement(slot["issued"], slot["measured"], slot["onset"], latest, batch[mode][0])
    return dict(seed=ref["seed"], level=ref["level"], group=group, offer=0, proof=proof, checks=checks,
                switch=base["switch"], slots=slots)


def main(n, wait=False):
    files = [*study.inputs(), Path(__file__), *(Path(m.__file__) for m in
             (fit, screen, historical, prior, prior.motion_quality, data, data.engine, shaft_learning))]
    fitted = screen.weights()
    constants = old.archive.sim.constants()
    with data.engine.runtime() as (play, sim):
        rows = []
        for i in study.INDICES[:n]:
            if wait:
                last = study.MODES[-1] if i < 24 else "select"
                due = time.monotonic() + 180
                path = ROOT / f"cost-{last}-{i}.json"
                while not (path.exists() and path.read_bytes().endswith(b"\n")):
                    if time.monotonic() > due:
                        raise TimeoutError(path)
                    time.sleep(1)
            row = one(i, files, constants, fitted, play, sim)
            rows.append(row)
            print(i, data.cpu(), [s["hits"] for s in row.get("slots", {}).values()], flush=True)
    if n != len(study.INDICES):
        return
    live = [r for r in rows if r["level"]]
    matched = [dict(r, slots={k: dict(s, motion=s["matched"]) for k, s in r["slots"].items()}) for r in live]
    full = historical.groups(live)
    paired = historical.groups(matched)
    historical.show("full", full["all"])
    historical.show("matched", paired["all"])
    cost = sum(v["cpu"] for row in rows for v in row["proof"].values())
    fit.save("play.json.gz", files, rows=rows, full=full, matched=paired, generation_cpu=cost)


if __name__ == "__main__":
    pending = "--pending" in sys.argv
    main(len(study.INDICES) if pending or len(sys.argv) == 1 else int(sys.argv[1]), pending)
