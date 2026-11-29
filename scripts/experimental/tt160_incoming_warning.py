"""Find the earliest fresh incoming camera observation that supports useful outcome prediction."""

import argparse
from pathlib import Path

import numpy as np

from . import tt119_short_experience as base
from . import tt159_early_error_warning as previous
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt160_incoming_warning")
PLAN = ROOT / "protocol.json"
GATES = (1.10, 0.65, 0.20, -0.25, -0.65, -0.90)
mpc = base.course.mpc


def seal():
    original = _read(previous.ROOT / "results.json")
    if any(v["eligible"] for k, v in original["groups"].items() if k != "incoming"):
        raise ValueError(
            "Early outgoing comparison already warranted motor intervention"
        )
    rules = dict(
        previous=_hash(previous.ROOT / "results.json"),
        sources={k: _hash(p) for k, (_, p) in previous.GROUPS.items()},
        gates=list(GATES),
        rule="Reissue all archived 48 training and 24 release-disjoint validation games. Use the same true stereo and encoders, with native events matched after execution. After each prior legal reward, record the first fresh public inward-flight estimate in each successive longitudinal band. These are camera/timing diagnostic gates. Realized paddle events provide post-hoc timing and outcome labels only, with all delivered offers counted. Compare a regularized quadratic logistic payment predictor using only optical position/velocity to adding current encoder positions and reference lag, both fixed before the held examination. Lock an earlier intervention clock only if its >=0.5 miss alerts catch at least 5 actual misses on >=3 held releases, >=75% precision, Brier below the training-prevalence control and >=250ms median lead on alerted contacts, all such contacts after the cue. Also record missing cues, cues before actual far contact, and terminal misses without contact separately.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != rules:
        raise ValueError("Changed incoming-clock study")
    _write(PLAN, rules)


def capture(split):
    p = previous.GROUPS[split][1]
    plan = _read(PLAN)
    if plan["sources"][split] != _hash(p):
        raise ValueError("Changed source games")
    source = _read(p)
    dest = ROOT / (split + ".json.gz")
    out = (
        _read(dest)
        if dest.exists()
        else dict(plan=_hash(PLAN), source=_hash(p), games=[])
    )
    if out["plan"] != _hash(PLAN) or out["source"] != _hash(p):
        raise ValueError("Wrong optical history")
    ready = np.asarray(source["ready"])
    with base.enabled(), mpc.centered(ready):
        arena = mpc.arena()
        camera, rig, stride, low, high = mpc.resources(arena)
        try:
            for i, row in enumerate(source["rows"]):
                if i < len(out["games"]):
                    continue
                c = source["cards"][i]
                arena.launch(row["shot"], card=c)
                arena.partner.reset(seed=c["seed"])
                eye = mpc.Vision(rig, arena.control_dt, raw=True)
                eye.eye = mpc.LearnedOptics(eye.eye, base.course.OPTIC)
                ref = ready.copy()
                pending = {}
                examples = []
                opened = False
                for t, u in enumerate(row["actions"]):
                    q = arena.joints.copy()
                    x = mpc.observed(
                        eye, t, camera.capture() if t % 2 == 0 else None, q
                    )
                    if t % 2 == 0 and x is not None and x[4] < -0.9:
                        for g in GATES:
                            k = str(g)
                            if k not in pending and g - 0.28 < x[1] <= g:
                                pending[k] = dict(
                                    tick=t,
                                    ball=x.tolist(),
                                    q=q[:5].tolist(),
                                    lag=(ref[:5] - q[:5]).tolist(),
                                )
                    ref = np.clip(ref + np.array(u) * stride, low, high)
                    _, _, done, _, info = arena.exchange(np.array(u), mpc.FAR_COMMAND)
                    for event in info["events"]:
                        if event["kind"] != "legal_return":
                            continue
                        if event["side"] == -1:
                            opened = True
                        else:
                            if opened:
                                examples.append(dict(cues=pending, paid=True))
                            opened = False
                            pending = {}
                if opened and done:
                    examples.append(dict(cues=pending, paid=False))
                actual = [
                    v for v in row["placements"]["delivered"] if v.get("near_bounce")
                ]
                if digest_json(arena.events) != digest_json(row["events"]) or len(
                    actual
                ) != len(examples):
                    raise ValueError("Replay or number of actual offers differs")
                for v, o in zip(examples, actual, strict=True):
                    if v["paid"] != bool(o["near_landed"]):
                        raise ValueError("Referee and payment differ")
                    v["far_time"] = o["far_contact"]["time"]
                    v["near_time"] = (
                        o["near_contact"]["time"] if o.get("near_contact") else None
                    )
                    v["terminal_time"] = (
                        row["events"][-1]["time"] if not v["paid"] else None
                    )
                out["games"].append(
                    dict(
                        id=c["id"], events=digest_json(row["events"]), examples=examples
                    )
                )
                _write(dest, out)
                print(split, i + 1, c["id"], len(examples), flush=True)
        finally:
            camera.renderer._gl_context.make_current()
            camera.close()
            arena.close()


def read(split, g, body):
    d = _read(ROOT / (split + ".json.gz"))
    if len(d["games"]) != len(_read(previous.GROUPS[split][1])["rows"]):
        raise ValueError("Incomplete optical corpus")
    rows = []
    signals = []
    for game in d["games"]:
        for offer in game["examples"]:
            cue = offer["cues"].get(str(g))
            if cue is None:
                continue
            v = cue["ball"]
            if body:
                v = [*v, *cue["q"], *cue["lag"]]
            now = cue["tick"] / 60.0
            remaining = None if offer["near_time"] is None else offer["near_time"] - now
            rows.append(
                (
                    game["id"],
                    int(not offer["paid"]),
                    np.array(v),
                    remaining if remaining is not None else 0.0,
                )
            )
            signals.append((now - offer["far_time"], remaining))
    return rows, signals


def assess():
    results = {}
    params = {}
    for g in GATES:
        for body in (False, True):
            tr, _ = read("train", g, body)
            te, times = read("exam", g, body)
            if set(r[0] for r in tr) & set(r[0] for r in te):
                raise ValueError("Release leakage")
            stats, (mean, scale, w) = previous.evaluate(tr, te)
            h = previous.expit(
                previous.basis(np.array([v[2] for v in te]), mean, scale) @ w
            )
            alarm = h >= 0.5
            leads = [
                n
                for use, (_, n) in zip(alarm, times, strict=True)
                if use and n is not None
            ]
            stats.pop("median_far_lead")
            stats.update(
                alerted_contacts=len(leads),
                alerted_no_contacts=int(alarm.sum()) - len(leads),
                alerted_before_actual_far=sum(
                    bool(use) and t[0] < 0 for use, t in zip(alarm, times, strict=True)
                ),
                contact_leads_s=np.quantile(leads, [0, 0.5, 1]).tolist()
                if leads
                else [],
                eligible=bool(
                    stats["flagged_misses"] >= 5
                    and stats["flagged_miss_releases"] >= 3
                    and stats["precision"] >= 0.75
                    and stats["brier"] < stats["base"]
                    and leads
                    and min(leads) > 0
                    and np.median(leads) >= 0.25
                ),
            )
            label = f"{g}-" + ("body" if body else "optical")
            results[label] = stats
            for n, v in (("mean", mean), ("scale", scale), ("weights", w)):
                params[label + "-" + n] = v
    _write(ROOT / "results.json", dict(groups=results, plan=_hash(PLAN)))
    np.savez_compressed(ROOT / "readouts.npz", **params)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "train", "exam", "assess"))
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "assess":
        assess()
    else:
        capture(a.stage)
