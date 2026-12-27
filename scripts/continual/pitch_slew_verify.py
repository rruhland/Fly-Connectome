"""CL1827. Reconstruct each issued movement and body's response from its own prefix."""
import gzip
import json
from pathlib import Path
import time

import numpy as np

from . import pitch_slew_play as study, pitch_slew_fit as fit
from .pitch_slew_fit import historical, prior, data, original, motor, old, trial, ROOT, check

STEP = motor.motor.rate.STEP


def verify_inputs(x, baseline, e, u, q, start, switch, clock, role, setting, taps):
    """Check phase and raw rates independently before comparing saturated commands."""
    for j, t in enumerate(e["frames"]):
        k = start+j
        np.testing.assert_array_equal(q[k, 6:9], t["encoder"])
        body = q[k, 3:6]
        np.testing.assert_allclose(body, t["rateReadout"]["body"], rtol=0., atol=1.e-9)
        if role == "prior" or switch is None or j < switch:
            assert not t.get("discovery") and not t.get("slew") and not t.get("driveChange")
            continue
        note = t["discovery"]
        np.testing.assert_allclose(note["taps"], taps, rtol=0., atol=1.e-9)
        np.testing.assert_allclose([note["phase"], note["period"]], clock[j-switch, :2], rtol=0., atol=1.e-9)
        ramp = motor.profile(clock)[j-switch]
        np.testing.assert_allclose(t["slew"]["ramp"], ramp, rtol=0., atol=1.e-9)
        ref = u[k-1, 1:4] - e["origin"]
        v = u[k-1, 1:4] - u[k-2, 1:4]
        pos = q[k, 6:9] / STEP
        last = q[k-1, 6:9] / STEP
        f = np.stack([np.ones(3), np.clip((body-.45)/.32, -1.5, 1.5), ref/24, v/8,
                      (ref-ref.mean())/8, np.clip((ref+e["origin"]-pos)/16, -2, 2), (pos-last)/8], axis=1)
        raw = (x[j, 2:].reshape(3, 11)[:, :7]*f).sum(axis=1)
        np.testing.assert_allclose(raw, t["slew"]["base"], rtol=0., atol=1.e-9)
        if ramp > 0 and setting[1] > 0:
            previous = u[k-2, 1:4]-u[k-3, 1:4]
            bias = .32*v-.10*ref
            raw = motor.correct(raw+bias, v, previous, ramp*setting[1], setting[0]=="shared")-bias
        np.testing.assert_allclose(raw, note["raw"], rtol=0., atol=1.e-9)
        base = (baseline[j, 2:].reshape(3, 11)[:, :7]*f).sum(axis=1)
        np.testing.assert_allclose(raw-base, t["driveChange"], rtol=0., atol=1.e-9)


def reconstruct(i, mode, row, state, p, fitted, setting, play, sim):
    e = data.engine.example(i, row, p, mode)
    baseline = data.fit.baseline(e)
    x, switch, clock = motor.inputs(baseline, e["frames"], fitted, [setting])
    start, stop = e["r"]["start"], e["stop"]
    memory = state[None].copy()
    learning = "fixed" if mode == "frozen" else "carry"
    u, q = play(p, e, x, memory, learning=learning, detail=True)
    if mode == "frozen":
        np.testing.assert_array_equal(memory[0], state)
    failure = check.audit(e, u, data.common.validate)
    np.testing.assert_array_equal(u[0], e["tape"], err_msg=str((i, mode)))
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in row["trace"][16:]], rtol=0., atol=1.e-8)
    verify_inputs(x[0], baseline, e, u[0], q[0], start, switch, clock, mode, setting, fitted["taps"])
    slot, = historical.info(sim, e, row, u, q)
    contacts = slot["contacts"]
    np.testing.assert_allclose(contacts[contacts[:, 3] > 0], np.array(e["r"]["expected"]).reshape(-1, 5),
                               rtol=0., atol=1.e-7)
    assert slot["hits"] == old.check.count(row, 45) and slot["high"] == old.check.count(row, 50)
    slot.update(onset=start, stop=stop, deadline=e["deadline"], decisions=len(e["frames"]),
                switch=switch, end=row["end"], clock=clock, strict_end_failure=failure)
    return slot


def one(i, files, constants, fitted, settings, play, sim):
    group = trial.group(i)
    batch, ends, states, proof = {}, {}, {}, {}
    for mode in study.MODES if i < 24 else ("select",):
        with study.config(mode, settings):
            row, proof[mode], ends[mode], states[mode] = old.verify(i, mode, files)
        batch[mode] = [row]
    if i >= 24:
        assert row["level"] is None and not any(t["started"] or t.get("driveChange") for t in row["trace"])
        return dict(seed=row["seed"], level=None, proof=proof)
    ref = batch["prior"][0]
    with study.config("prior", settings):
        p = old.mechanics(i, ref, constants)
        with trial.config(i):
            checks, = old.check.compare(group, batch, ends)
    slots = {}
    for mode in study.MODES:
        row, = batch[mode]
        assert all(ref[k] == row[k] for k in ("warm", "idle", "prefix", "local_body"))
        name = "ordinary" if mode == "prior" else mode
        slots[name] = reconstruct(i, mode, row, states[mode], p, fitted, settings[name]["slew"], play, sim)
    base = slots["phase"]
    latest = min(slot["stop"] for slot in slots.values())
    for mode in study.MODES:
        slot = slots["ordinary" if mode == "prior" else mode]
        assert base["onset"] == slot["onset"]
        j = slot["first"] = original.first(slot["issued"], base["issued"])
        if mode != "frozen":
            assert base["switch"] == slot["switch"]
            if j is not None:
                assert slot["switch"] is not None and j >= slot["onset"] + slot["switch"]
        for role in ("prior", "phase", "shared"):
            k = original.first(slot["issued"], slots["ordinary" if role == "prior" else role]["issued"])
            cut = 17+k if k is not None else len(ref["trace"])
            assert all(a["obs"] == b["obs"] for a, b in
                       zip(batch[role][0]["trace"][:cut], batch[mode][0]["trace"][:cut], strict=True))
        slot["matched"] = prior.movement(slot["issued"], slot["measured"], slot["onset"], latest, batch[mode][0])
    return dict(seed=ref["seed"], level=ref["level"], group=group, offer=0, proof=proof, checks=checks,
                switch=base["switch"], slots=slots)


def main():
    sources = [*study.inputs(), Path(__file__), Path(fit.__file__)]
    fitted, settings = original.weights(), study.choices()
    constants = old.archive.sim.constants()
    totals, rows = [], []
    with fit.runtime() as (play, sim):
        for i in study.INDICES:
            record = ROOT/f"check-{i}.json.gz"
            totals.append(record)
            if record.exists():
                item = json.loads(gzip.decompress(record.read_bytes()))
                assert data.pins(map(Path, item["pins"])) == item["pins"]
                rows.append(item["row"])
                continue
            last = study.MODES[-1] if i < 24 else "select"
            path = ROOT/f"cost-{last}-{i}.json"
            due = time.monotonic()+250
            while not (path.exists() and path.read_bytes().endswith(b"\n")):
                if time.monotonic() > due:
                    raise TimeoutError(path)
                time.sleep(1)
            files = sources.copy()
            start = data.cpu()
            row = one(i, files, constants, fitted, settings, play, sim)
            fit.save(record, files, row=row, check_cpu=data.cpu()-start)
            rows.append(row)
            print(i, data.cpu(), [s["hits"] for s in row.get("slots", {}).values()], flush=True)
    live = [r for r in rows if r["level"]]
    matched = [dict(r, slots={k: dict(s, motion=s["matched"]) for k, s in r["slots"].items()}) for r in live]
    full = historical.groups(live)
    paired = historical.groups(matched)
    historical.show("full", full["all"])
    historical.show("matched", paired["all"])
    cost = sum(v["cpu"] for row in rows for v in row["proof"].values())
    fit.save(ROOT/"play.json.gz", [*sources, *totals], full=full, matched=paired, generation_cpu=cost)


if __name__ == "__main__":
    main()
