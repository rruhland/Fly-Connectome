"""Audit exact executed command prefixes in ordinary camera-initialized native search."""

import argparse
import ctypes
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt83_population_eval as earlier
from . import tt29_rally_physics as physics
from .tt39_carry_joints import Carried
from .tt4_transfer_trial import _hash, _read, _write

mpc, school, course, season = earlier.mpc, earlier.school, earlier.course, earlier.season
ROOT = Path("artifacts/tt118_issued_prefix")
PLAN, OUT = ROOT / "protocol.json", ROOT / "audit.json"
CPP = Path(physics.__file__).with_name("tt29_rally_rollout.cpp")
HARD = (8056, 12866, 8544, 6765)
ROUTINE = tuple(Path("artifacts") / (name + ".json.gz") for name in (
    "tt42/after12", "tt46_season/learning-48", "tt42/diverse-evaluation"))
DEPTHS = (1, 2, 3, 5, 10, 21)


def seal():
    archived = _read(earlier.PLAN)["cases"]
    cases = [r for r in archived if r["id"] in {*HARD, 11884}]
    seen = {r["id"] for r in cases}
    for source in ROUTINE:
        doc = earlier.source(source)
        pick = None
        for i, (c, row) in enumerate(zip(doc["cards"], doc["rows"])):
            if c["id"] in seen:
                continue
            for hit in row["placements"]["delivered"]:
                if not hit["near_landed"] or not all(hit.get(k) for k in ("far_contact", "near_contact", "near_bounce")):
                    continue
                search = next((s for s in row["searches"] if s.get("p") and -.99 < s["p"][1] < -.53
                               and hit["far_contact"]["step"] + 4 < s["tick"] < hit["near_contact"]["step"] - 7), None)
                if search:
                    pick = dict(source=str(source), id=c["id"], i=i, tick=search["tick"],
                                leg=hit["leg"], roster="routine", was_legal=True)
                    break
            if pick:
                break
        if not pick:
            raise ValueError(f"No archived accepted reading in {source}")
        cases.append(pick)
        seen.add(pick["id"])
    original = (earlier.PLAN, CPP, mpc.BANK, course.OPTIC, course.PRACTICE, season.CARRY,
                season.CARRY.with_suffix("").with_suffix(".npz"), season.fresh.RISK)
    paths = set(original) | {Path(c["source"]) for c in cases}
    data = dict(schema="tt118-issued-native-prefix-1", cases=cases,
                files={str(p): _hash(p) for p in sorted(paths)},
                threshold=dict(native_step_upper_bound=.10, distinct_whole_collapse_on_no_plan=.05),
                rule="Four saved difficult receptions and four routine prior legal controls. Reconstruct causal RGB and encoders using their recorded action tapes. With stock installed motor memory, audit one ordinary replan per fork and restore a preceding replan from public history when it is adjacent. Count equal issued controls only within a native batch from the same state, after any TT45 reuse. No continuation or actual action experiment in this audit.")
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists() and _read(PLAN) != data:
        raise ValueError("Changed sampler protocol")
    _write(PLAN, data)
    print("sealed", [(r["id"], r["tick"], r["roster"]) for r in cases], flush=True)


def compile_probe(tmp):
    source = CPP.read_text()
    replacement = '''
                    if (audit) {
                        const size_t width = model->nu + model->nq + 2 * model->nv + 15;
                        double* out = audit + ((static_cast<size_t>(i)*frames + t)*micro + tick)*width;
                        out = std::copy(d->ctrl, d->ctrl + model->nu, out);
                        out = std::copy(d->qpos, d->qpos + model->nq, out);
                        out = std::copy(d->qvel, d->qvel + model->nv, out);
                        out = std::copy(d->qacc_warmstart, d->qacc_warmstart + model->nv, out);
                        out = std::copy(d->geom_xpos + 3*blade, d->geom_xpos + 3*blade + 3, out);
                        out = std::copy(d->geom_xmat + 9*blade, d->geom_xmat + 9*blade + 9, out);
                        *out++ = static_cast<double>(d->ncon);
                        *out++ = static_cast<double>(d->nefc);
                        *out = d->time;
                    }
'''
    patchpoints = (
        ("double* traces, double* approaches) {", "double* traces, double* approaches, double* audit) {"),
        ("                    mj_step(model, d);\n", "                    mj_step(model, d);\n" + replacement),
        ("near_count, feedback, traces, nullptr);", "near_count, feedback, traces, nullptr, nullptr);"),
    )
    for old, new in patchpoints:
        if source.count(old) != 1:
            raise ValueError(f"Cannot safely instrument source at {old!r}")
        source = source.replace(old, new)
    cpp, target = Path(tmp) / "instrumented.cpp", Path(tmp) / "instrumented.so"
    cpp.write_text(source)
    package = Path(physics.mujoco.__file__).parent
    library = next(package.glob("libmujoco.so.*"))
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-fopenmp",
                    "-I", str(package / "include"), str(cpp), str(library), f"-Wl,-rpath,{package}",
                    "-o", str(target)], check=True)
    probe = ctypes.CDLL(str(target)).trial_strokes_v5
    probe.argtypes = (*physics._native_trials()[0].argtypes, ctypes.c_void_p)
    probe.restype = None
    return probe


def exact(a, b):
    return (a is None and b is None) or (a is not None and b is not None
        and np.array_equal(a.view(np.uint64), b.view(np.uint64)))


def prefix_counts(goals, issued, nu, micro):
    count, steps, _ = issued.shape
    if count != len(goals):
        raise ValueError("Misaligned issued-command tape")
    durable = np.isfinite(issued[:, :, -1])
    lengths = np.sum(durable, axis=1)
    if not np.array_equal(durable, np.arange(steps)[None, :] < lengths[:, None]):
        raise ValueError("Native microstep tape has gaps")
    nominal = [np.ascontiguousarray(g).tobytes() for g in goals]
    ids = [0] * count
    issued_steps = unique_steps = checked = 0
    frame_depths = {}
    for j in range(int(max(lengths, default=0))):
        active = np.flatnonzero(durable[:, j]).tolist()
        groups = {}
        for i in active:
            state = issued[i, j]
            key = (ids[i], state[:nu].tobytes())
            if key not in groups:
                groups[key] = len(groups) + 1, i
            else:
                ref = groups[key][1]
                if not exact(state, issued[ref, j]):
                    raise ValueError("Identical issued control prefix but changed native body/ball state")
                checked += 1
            ids[i] = groups[key][0]
        issued_steps += len(active)
        unique_steps += len(groups)
        if (j+1) % micro == 0 and (j+1)//micro in DEPTHS:
            frame_depths[str((j+1)//micro)] = dict(reached=len(active), issued_groups=len(groups))
    end = {}
    for i in range(count):
        end.setdefault((int(lengths[i]), ids[i]), set()).add(nominal[i])
    return dict(candidates=count, nominal_unique=len(set(nominal)), horizon_frames=steps//micro,
                native_microsteps=issued_steps, distinct_prefix_microsteps=unique_steps,
                exact_shared_state_checks=checked, depth=frame_depths,
                full_issued_groups=len(end), distinct_nominal_full_aliases=sum(len(v)-1 for v in end.values()),
                no_contact=None)


class Monitor:
    def __init__(self, rollout, probe):
        self.rollout, self.probe = rollout, probe
        self.original = rollout.trajectories
        self.batches = []

    def __call__(self, goals, target, cutoff, *, feedback=None, traces=None, approaches=None):
        model = self.rollout.model
        micro = self.rollout.micro
        width = model.nu + model.nq + 2*model.nv + 15
        issued = np.full((len(goals), goals.shape[1]*micro, width), np.nan)
        fields = dict(feedback=feedback, traces=traces, approaches=approaches)
        initial = {k: None if v is None else v.copy() for k, v in fields.items()}
        start = process_time()
        baseline = self.original(goals, target, cutoff, **fields)
        cpu = process_time() - start
        expected = {k: None if v is None else v.copy() for k, v in fields.items()}
        for k, v in fields.items():
            if v is not None:
                v[...] = initial[k]
        with patch.object(self.rollout, "trial", lambda *args: self.probe(*args, issued.ctypes.data)):
            actual = self.original(goals, target, cutoff, **fields)
        if not all(exact(u, v) for u, v in zip(baseline, actual)) or not all(exact(v, expected[k]) for k, v in fields.items()):
            raise ValueError("Instrumented rate, score or trace differs from unmodified native")
        batch = prefix_counts(goals, issued, model.nu, micro)
        batch.update(trace=traces is not None, legal=int(np.isfinite(actual[1][:,0]).sum()),
                     no_contact=(None if feedback is None else int(np.sum(feedback[:, 1] == 0))),
                     stock_native_cpu_s=cpu)
        self.batches.append(batch)
        return actual


def warm(actor, a, raw, ready, rig, history, eye, tick, q, ref, row):
    past = [s["tick"] for s in row.get("searches", []) if tick - 8 <= s["tick"] < tick]
    previous = max(past, default=-1)
    tape = mpc.Vision(rig, a.control_dt, raw=True)
    tape.eye = mpc.LearnedOptics(tape.eye, course.OPTIC)
    for j, img, q0, r0 in history:
        z = mpc.observed(tape, j, img, q0)
        actor.engine.observe(j, tape.eye, q0, r0.copy())
        if j == previous and z is not None and z[4] < -.9:
            goal, conf = raw.get(z, q0)
            base = ready if goal is None else ready + conf*(goal-ready)
            actor.search(j, z, q0, r0, base)
    actor.engine.observe(tick, eye.eye, q, ref.copy())


def run():
    plan = _read(PLAN)
    if any(_hash(Path(p)) != digest for p, digest in plan["files"].items()):
        raise ValueError("Locked sampler sources changed")
    results = dict(protocol=_hash(PLAN), rows=[], complete=False)
    with np.load(mpc.BANK) as bank:
        raw = mpc.DeepField(bank, "local")
    carry = _read(season.CARRY)
    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    docs = {}
    with TemporaryDirectory(prefix="tt118-probe-") as tmp, school.enabled():
        probe = compile_probe(tmp)
        for case in plan["cases"]:
            start = process_time()
            s = case["source"]
            if s not in docs:
                docs[s] = earlier.source(Path(s))
            doc = docs[s]
            row, card = doc["rows"][case["i"]], doc["cards"][case["i"]]
            tick, ready = case["tick"], np.asarray(doc["ready"])
            with mpc.centered(ready):
                a = mpc.arena()
                cam, rig, *_ = mpc.resources(a)
                with patch.object(mpc, "Fragments", lambda b, e: Carried(b, e, practice=[course.PRACTICE], held=set())):
                    actor = season.Player(mpc.BANK, raw, coverage=rank, variant="elastic", budget=28)
                try:
                    course.resume(actor, season.CARRY.with_suffix("").with_suffix(".npz"), carry)
                    actor.begin()
                    eye, x, q, ref, _, encoder, history = school.observed_prefix(a, cam, rig, card, row, tick, a._arm_ids[1][2])
                    if x is None or encoder is None or x[4] >= -.9:
                        results["rows"].append(dict(case=case, skipped="no public inbound observation"))
                        continue
                    warm(actor, a, raw, ready, rig, history, eye, tick, q, ref, row)
                    usable_warm = actor.best is not None and tick - actor.tick < mpc.HORIZON - 1
                    drive, conf = raw.get(x, q)
                    base = ready if drive is None else ready + conf*(drive-ready)
                    m = Monitor(actor.engine.predict,probe)
                    with patch.object(actor.engine.predict, "trajectories", m):
                        actor.search(tick, x, q, ref, base)
                    note = actor.notes[-1] if actor.notes and actor.notes[-1]["tick"] == tick else None
                    results["rows"].append(dict(case=case, same_archived_release=card["id"] == case["id"],
                        public_x=x.tolist(), warm=usable_warm, note=note, batches=m.batches,
                        prior_tt45_reused=actor.diag.get("reused_native_candidates", 0), cpu_s=process_time()-start))
                    print("fork", case["id"], "batches", len(m.batches), "legal", bool(note and note.get("chosen")),
                          "steps shared / total", sum(b["exact_shared_state_checks"] for b in m.batches),
                          sum(b["native_microsteps"] for b in m.batches), flush=True)
                finally:
                    actor.close()
                    cam.renderer._gl_context.make_current()
                    cam.close()
                    a.close()
            _write(OUT, results)
    results.update(complete=True, summary=summarize(results))
    _write(OUT, results)
    print(results["summary"], flush=True)


def summarize(results):
    batches = [b for r in results["rows"] for b in r.get("batches", [])]
    no_plans = [b for r in results["rows"] if not (r.get("note") or {}).get("chosen") for b in r.get("batches", [])]
    summary = Counter()
    for b in batches:
        for k in ("candidates", "nominal_unique", "native_microsteps", "distinct_prefix_microsteps",
                  "exact_shared_state_checks", "distinct_nominal_full_aliases"):
            summary[k] += b[k]
    summary = dict(summary, batches=len(batches), cases=len(results["rows"]))
    summary["native_step_upper_bound"] = summary["exact_shared_state_checks"] / summary["native_microsteps"]
    summary["no_plan_distinct_nominal_full_alias_fraction"] = sum(b["distinct_nominal_full_aliases"] for b in no_plans) / max(1,sum(b["nominal_unique"] for b in no_plans))
    summary["shares_by_frame_depth"] = {}
    for d in map(str, DEPTHS):
        at_depth = [b["depth"][d] for b in batches if d in b["depth"]]
        reach = sum(r["reached"] for r in at_depth)
        summary["shares_by_frame_depth"][d] = dict(reached=reach, shared=reach-sum(r["issued_groups"] for r in at_depth))
    summary["stock_native_cpu_s"] = sum(b["stock_native_cpu_s"] for b in batches)
    summary["replayed_prefix_controls"] = sum(r["case"]["tick"] for r in results["rows"])
    summary["strata"] = {}
    groups = dict(no_plan=no_plans)
    for r in results["rows"]:
        key = "routine" if r["case"]["roster"] == "routine" else "difficult"
        groups.setdefault(key, []).extend(r.get("batches", []))
    for name, group in groups.items():
        summary["strata"][name] = {k: sum(b[k] for b in group) for k in (
            "candidates", "native_microsteps", "exact_shared_state_checks", "distinct_nominal_full_aliases")}
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("seal", "run", "report"))
    mode = p.parse_args().mode
    if mode == "seal":
        seal()
    elif mode == "run":
        run()
    else:
        d = _read(OUT)
        d["summary"] = summarize(d)
        _write(OUT,d)
