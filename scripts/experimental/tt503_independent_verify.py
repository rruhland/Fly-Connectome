"""Audit the frozen TT503 corpus or recount/reissue its signed held tapes."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
from statistics import median

import numpy as np

from . import tt43_temporal_servo as early, tt462_streak_witness as witness
from . import tt478_short_footwork as opponent
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


ROOT = Path("artifacts/tt503_factored_servo")
PLAN = ROOT / "protocol.json"
SOURCE = ROOT.parent / "tt476_teacher_capacity"
ENTRANCE = ROOT.parent / "tt487_teacher_residual"
ROLES = {"phased": 24, "residual": 24, "pooled": 8}


def confirmed_plan():
    p = _read(PLAN)
    original = _read(ENTRANCE / "protocol.json")
    pins = {**p["pins"], **original["pins"]}
    if any(_hash(Path(k)) != v for k, v in pins.items()):
        raise ValueError("TT503 or nested TT487 input hash changed")
    if p["demos"] != original["demos"]:
        raise ValueError("Decomposition used another controlled-teacher cohort")
    model = ROOT / "targets.npz"
    if _hash(model) != _read(ROOT / "decomposition.json")["weights"]:
        raise ValueError("Wrong published after-fit target arrays")
    return p


def template_key(q, reference, raw, previous, remembered, hidden):
    q = q[:5]
    delta = np.zeros(5) if previous is None else q - previous
    optics = remembered if hidden < 10 else np.zeros(6)
    return np.r_[optics / [.16, .15, .09, .85, 1.2, 1.2], min(hidden, 10)/2.,
                 q / .35, delta / .04, (reference[:5]-q) / .22, (raw[:5]-reference[:5]) / .28]


def rows_in(value):
    """Find explicit ID/seed objects without treating allocator pools as played games."""
    if isinstance(value, dict):
        if any(type(value.get(k)) is int for k in ("id", "release")):
            yield value
        for sub in value.values():
            yield from rows_in(sub)
    elif isinstance(value, list):
        for sub in value:
            yield from rows_in(sub)


def allocation(p):
    pool, raw = witness.measured()
    held = {c["id"] for c in p["assessment"]}
    assigned = held | set(p["continuation_ids"])
    seeds = {c[k] for c in p["assessment"] for k in ("seed", "reply_seed")}
    fp = lambda j: digest_json({k: v for k, v in pool.rotate(raw[j]).items() if k != "id"})
    stamps = {fp(j) for j in assigned}
    if not (len(held) == len(p["assessment"]) == 24 and len(stamps) == len(assigned) == 80
            and len(seeds) == 48 and all(j % 16 == 3 for j in assigned)):
        raise ValueError("Unexpected prospective assignments, measured fingerprints or seeds")
    for c in p["assessment"]:
        if p["shots"][str(c["id"])] != pool.rotate(raw[c["id"]]):
            raise ValueError("Unchanged measurement identity could not be proven")
    histories = set()
    for folder in ROOT.parent.glob("tt*"):
        number = folder.name.split("_")[0][2:]
        if not number.isdigit() or int(number) >= 503:
            continue
        for path in folder.rglob("*.json"):
            if ("protocol" in path.stem or path.stem.endswith("-plan")
                    or path.name in ("plan.json", "design.json")
                    or path.stem.endswith(("-allocation", "allocation", "starts"))):
                histories.add(path)
        if int(number) >= 462:
            histories.update(folder.rglob("streak-*.json.gz"))
    declared = _read(early.ROOT / "prior.json")
    for path in early.SOURCES:
        if _hash(path) != declared["inputs"][path.name]:
            raise ValueError("Changed paid source checkpoint underlying TT43's temporal readout")
        histories.add(path.with_suffix(".json"))
    historical_ids, historical_seeds = set(), set()
    for f in sorted(histories):
        for row in rows_in(_read(f)):
            historical_ids.update(row[k] for k in ("id", "release") if type(row.get(k)) is int)
            historical_seeds.update(row[k] for k in ("seed", "reply_seed") if type(row.get(k)) is int)
    known = {fp(j) for j in historical_ids if j in raw}
    first = {fp(j) for j in held}
    return dict(
        manifest_and_prior_streak_files=len(histories),
        known_physical_release_ids=len(historical_ids.intersection(raw)),
        held_count=len(held), continuation_pool=len(assigned-held), first_seed_count=len(seeds),
        held_id_overlap=sorted(held & historical_ids),
        continuation_id_overlap=sorted((assigned-held) & historical_ids),
        first_seed_overlap=sorted(seeds & historical_seeds),
        held_fingerprint_overlap_count=len(known & first),
        continuation_fingerprint_overlap_count=len(known & (stamps-first)),
        note="Independently searched prior manifests, actual archived streaks from TT462 onward, "
             "and both TT43 source receipts. A continuation pool is a pool of measured "
             "launches, not independent draws without replacement.")


def corpus():
    p = confirmed_plan()
    temporal = early.reload(early.ROOT / "prior.npz")
    with np.load(ROOT / "targets.npz") as a, np.load(ENTRANCE / "residual.npz") as b:
        expected_age, expected_delta, expected_keys = a["ages"], a["targets"], b["keys"]
    k = 0
    counts = Counter()
    groups = []
    for name in p["demos"]:
        d = _read(Path(name))["record"]
        notes = {s["tick"]: s for s in d["searches"]}
        previous, remembered, missing, last = None, np.zeros(6), 20, -99
        current_plan_at, ttl = -99, 0
        continuous = []
        for z in d["public_demonstration"]:
            t, x = z["t"], None if z["x"] is None else np.asarray(z["x"])
            q, ref, raw = (np.asarray(z[key]) for key in ("q", "ref", "base_ref"))
            if x is None:
                missing += 1
            else:
                remembered, missing = x, 0
                if x[4] > .9:
                    last = current_plan_at = -99
            if n := notes.get(t):
                last = t
                if n["chosen"] or n.get("prepare"):
                    current_plan_at, ttl = t, 5 if n["chosen"] else 3
            age = t-last if t-last < 5 else -1
            leased = t-current_plan_at < ttl
            key = template_key(q, ref, raw, previous, remembered, missing)
            if age != expected_age[k] or not np.array_equal(key.astype(np.float32), expected_keys[k]):
                raise ValueError(f"Misaligned causal observation, phase or source at {name}:{t}")
            previous = q[:5]
            cheap = raw[:5].copy()
            if x is None or x[4] >= -.9:
                continuous.clear()
            else:
                continuous.append(np.r_[x, q[:5]])
                continuous = continuous[-7:]
                if len(continuous) == 7 and -.57 < x[1] < 1.35:
                    cheap += .65*np.clip(q[:5] + temporal.predict(early.feature(continuous))[0]
                                         - raw[:5], -.25, .25)
                    counts["temporal"] += 1
            delta = np.asarray(z["teacher_ref"])[:5] - cheap
            if not np.array_equal(delta.astype(np.float32), expected_delta[k]):
                raise ValueError(f"Stored factored supervision differs at {name}:{t}")
            counts.update({"possible": age >= 0, "actually_leased": leased,
                           "possible_not_leased": age >= 0 and not leased,
                           "nonzero_residual": bool(np.any(np.abs(delta) > 1e-9)),
                           "outside_nonzero_residual": age < 0 and bool(np.any(delta))})
            k += 1
        groups.append(dict(path=name, release=d["placements"]["card"]["id"],
                           clocks=len(d["public_demonstration"]), sha256=_hash(Path(name))))
    if k != len(expected_keys) or len(expected_delta) != k or len(expected_age) != k:
        raise ValueError("Omitted or extra training labels")
    if counts["outside_nonzero_residual"]:
        raise ValueError("A missing correction source exists outside the public clock scaffold")
    info = dict(plan=_hash(PLAN), immutable_target_arrays=_hash(ROOT/"targets.npz"),
                archived_training_clocks=k, training_indexes_and_labels=dict(counts), sources=groups,
                allocation=allocation(p))
    _write(ROOT/"independent-provenance.json", info)
    return info


def score_point(row):
    """Adjudicate from ordered receipts independently of TT503 and TT462 counters."""
    events, placed = row["events"], row["placements"]["delivered"]
    stops = [i for i, e in enumerate(events) if e["kind"] in ("point", "let", "timeout")]
    if len(stops) != 1:
        raise ValueError("Missing or doubled physical termination")
    end = stops[0]
    if any(e["kind"] != "separation" or abs(e["time"] - events[end]["time"]) >= 1e-9
           for e in events[end+1:]):
        raise ValueError("Second game activity after the official terminal")
    legal = [e for e in events[:end] if e["kind"] == "legal_return"]
    if legal and any(z["side"] != (1 if i % 2 == 0 else -1) for i, z in enumerate(legal)):
        raise ValueError("The independently observed legal receipts did not alternate")
    ticks = len(row["actions"])
    issued = np.asarray(row["actions"])
    if not ticks or issued.ndim != 2 or not np.isfinite(issued).all() or np.max(abs(issued)) > .8 + 1e-12:
        raise ValueError("Missing or invalid physical commands")
    near, far = legal[2::2], legal[1::2]
    n, f = len(near), len(far)
    if n != sum(bool(z["near_landed"]) for z in placed) or f != len(placed):
        raise ValueError("Score disagrees with measured landing ledger")
    for offer, landing in zip(placed, far, strict=True):
        if (offer["far_contact"] is None or offer["near_bounce"]["time"] != landing["time"]
                or (offer["near_landed"] and offer["near_contact"] is None)):
            raise ValueError("Credit was not physically issued by the correct paddles")
    t = {k: events[end][k] for k in ("kind", "winner", "reason", "time", "step") if k in events[end]}
    if t["kind"] == "let" and not f:
        reason = "let"
    elif t["kind"] != "point" or t.get("winner") not in (1, -1):
        raise ValueError("Unresolved or invalid scoring result")
    elif not f:
        reason = "no_playable_feed"
    else:
        reason = "opponent_miss" if t["winner"] == 1 else "arm_fault"
    stamps = [z["time"] for z in near]
    if (row["terminal"], row["counted_times"], row["offers"], row["reason"]) != (t, stamps, f, reason):
        raise ValueError("Archived displayed score or winner classification differs from referee")
    answered = max(0, f-1)
    if n - answered != int(reason == "opponent_miss"):
        raise ValueError("Unanswered credited shot did not really win a point")
    receipt = None
    if f:
        impact, touch = placed[0]["far_contact"], placed[0]["near_bounce"]
        release = next(e for e in events if e["kind"] == "separation" and e.get("collider") == "rival_racket"
                       and impact["time"] <= e["time"] <= touch["time"])
        receipt = digest_json([impact, release, touch])
    return dict(id=row["card"]["id"], legal=n, answered=answered, delivered=f, close=reason,
                terminal_reason=t.get("reason"), last_fault_touched=(
                    bool(placed[-1]["near_contact"]) if reason == "arm_fault" else None),
                incoming=receipt, opening_paid=bool(n), clocks=ticks)


def tape_file(i, role):
    return ROOT / f"streak-{i:02d}-{role}.json.gz"


def recount(i, role, p, extension_plan=None):
    file = (extension_plan.parent / tape_file(i, role).name if extension_plan
            else tape_file(i, role))
    data = _read(file)
    plan_hash = _hash(extension_plan or PLAN)
    weight_hash = _hash(ROOT/"targets.npz")
    if (data["plan"] != plan_hash or data.get("weights", weight_hash if extension_plan else None) != weight_hash
            or not data["complete"] or not data["points"]):
        raise ValueError(f"Incomplete or stale streak {i}/{role}")
    total, points, seeds = 0, [], set()
    for j, row in enumerate(data["points"]):
        c, shot = witness.required_serve(p, i, j)
        seed = c["seed"], c["reply_seed"]
        if (row["card"] != c or row["shot"] != shot or row["point_index"] != j
                or row["opening_count"] != total or seed in seeds):
            raise ValueError("Repeated or changed seed, count or measurement")
        seeds.add(seed)
        witness.verify_draws(c, row["placements"])
        q = score_point(row)
        total += q["legal"]
        if row["closing_count"] != total or (q["close"] == "arm_fault") != (j == len(data["points"])-1):
            raise ValueError("Count did not carry properly, or stopped before/after first true fault")
        points.append(dict(q, point=j, seed=seed))
    if data["returns"] != total:
        raise ValueError("Saved score disagrees with independent native tally")
    return dict(index=i, start=p["assessment"][i]["id"], width=p["assessment"][i]["exposure"],
                role=role, legal=total, points=points, source_sha256=_hash(file))


def totalize(rows):
    values = [r["legal"] for r in rows]
    points = [q for row in rows for q in row["points"]]
    first = [next(q for q in row["points"] if q["delivered"]) for row in rows]
    tails = [row["points"][-1] for row in rows]
    return dict(n=len(rows), scores=values, legal=sum(values), answered=sum(q["answered"] for q in points),
                delivered=sum(q["delivered"] for q in points), zero=values.count(0), median=median(values),
                p5=sum(v >= 5 for v in values), p10=sum(v >= 10 for v in values), best=max(values),
                best_point=max(q["legal"] for q in points), first_playable_paid=sum(q["opening_paid"] for q in first),
                endings=dict(Counter(q["close"] for q in points)),
                terminal_touches=sum(q["last_fault_touched"] for q in tails),
                terminal_faults=dict(Counter(q["terminal_reason"] for q in tails)))


def comparison(a, b):
    pairs, common, flips = [], 0, Counter()
    for left, right in zip(a, b, strict=True):
        if left["index"] != right["index"]:
            raise ValueError("Nonpaired release comparison")
        diff = right["legal"] - left["legal"]
        pairs.append(diff)
        for l, r in zip(left["points"], right["points"]):
            if l["incoming"] is not None and l["incoming"] == r["incoming"]:
                common += 1
                flips[(l["opening_paid"], r["opening_paid"])] += 1
    return dict(gained=sum(d > 0 for d in pairs), tied=pairs.count(0), lost=sum(d < 0 for d in pairs),
                score_deltas=pairs, identical_native_point_openers=common,
                exact_opening_newly_paid=flips[(False, True)], exact_opening_lost_payment=flips[(True, False)])


def grade():
    p = confirmed_plan()
    official = _read(ROOT / "results.json")
    roles = {r: [recount(i, r, p) for i in range(n)] for r, n in ROLES.items()}
    totals = {r: totalize(rows) for r, rows in roles.items()}
    for r, g in totals.items():
        o = official["roles"][r]
        if (g["scores"], g["median"], g["legal"], g["zero"], g["best"]) != (
                o["scores"], o["median"], o["total"], o["zeros"], o["best"]):
            raise ValueError("Published panel differs from the independent scoreboard")
    if official["known_game_before"] != 12 or official["known_game_after"] != 12:
        raise ValueError("The archived incumbent sentinel failed")
    starts = dict(roles=totals, streams=roles,
                  widths={w: {r: totalize([row for row in rows if row["width"] == w])
                              for r, rows in roles.items()} for w in ("compact", "lateral")},
                  first_eight={r: totalize(rows[:8]) for r, rows in roles.items()},
                  paired_24=comparison(roles["residual"], roles["phased"]),
                  paired_pooled_phased_8=comparison(roles["pooled"], roles["phased"][:8]),
                  paired_residual_pooled_8=comparison(roles["residual"][:8], roles["pooled"]),
                  plan_sha256=_hash(PLAN))
    _write(ROOT / "independent-held.json", starts)
    return starts


def extension():
    p = confirmed_plan()
    main = grade()
    plan = ROOT / "pooled-extension/protocol.json"
    e = _read(plan)
    if any(_hash(Path(f)) != h for f, h in e["pins"].items()) or e["indices"] != list(range(8, 24)):
        raise ValueError("Different target checkpoint or held extent for pooled continuation")
    if any(e["prior"][r] != main["first_eight"][r]["scores"] for r in ROLES):
        raise ValueError("Incorrect first-eight discovery phase receipt")
    pool = [recount(i, "pooled", p, plan) for i in e["indices"]]
    stats = totalize(pool)
    official = _read(plan.parent/"results.json")
    if (official["subsequent"], official["median"], official["legal"], official["zeros"]) != (
            stats["scores"], stats["median"], stats["legal"], stats["zero"]):
        raise ValueError("Pooled extension does not match independent referee count")
    base = main["streams"]["residual"][8:]
    phased = main["streams"]["phased"][8:]
    result = dict(main_plan=_hash(PLAN), extension_plan=_hash(plan), pooled_later_16=stats,
                  incumbent_later_16=totalize(base), phased_later_16=totalize(phased),
                  incumbent_vs_pooled_later_16=comparison(base, pool),
                  phased_vs_pooled_later_16=comparison(phased, pool),
                  pooled_all_24_descriptive=totalize(main["streams"]["pooled"] + pool),
                  streams=pool)
    _write(ROOT/"independent-pooled-extension.json", result)
    return result


def select_pair(data):
    def top(row, q):
        return q["legal"], q["answered"], -row["index"], -q["point"]
    stream, point = max(((r, q) for r in data["streams"]["phased"] for q in r["points"]),
                        key=lambda pair: top(*pair))
    i, j = stream["index"], point["point"]
    available = [(role, r, q) for role in ("pooled", "residual") for r in data["streams"][role]
                 if r["index"] == i for q in r["points"] if q["point"] == j]
    if available:
        role, _, q = max(available, key=lambda item: (
            item[2]["legal"], item[2]["answered"], item[0] == "residual"))
        return (i, j, "phased"), (i, q["point"], role), True
    return (i, j, "phased"), (i, 0, "residual"), False


def select_pooled_pair(data, more):
    """A descriptive positive difference on the same physical receipt, not a held statistic."""
    candidates = []
    pooled = data["streams"]["pooled"] + more["streams"]
    for left, right in zip(data["streams"]["residual"], pooled, strict=True):
        i = right["index"]
        for a, b in zip(left["points"], right["points"]):
            if a["incoming"] and a["incoming"] == b["incoming"]:
                gain = b["legal"] - a["legal"]
                if gain >= 3 and b["legal"] >= 5:
                    candidates.append(((gain, b["legal"], i >= 8, -i, -b["point"]),
                                       (i, b["point"], "pooled"), (i, a["point"], "residual")))
    return max(candidates) if candidates else None


def prove_point_pair(a, b, matched, selection, path):
    records = []
    for i, j, role in (a, b):
        f = tape_file(i, role)
        if role == "pooled" and i >= 8:
            f = ROOT/"pooled-extension"/f.name
        row = _read(f)["points"][j]
        records.append((role, row, f, i))
    if matched and any(records[0][1][k] != records[1][1][k] for k in ("card", "shot")):
        raise ValueError("Claimed pair has a different physical launch")
    ready = _read(SOURCE/"protocol.json")["ready"]
    receipts = []
    with witness.court(ready) as (arena, clearance):
        for role, row, f, i in records:
            log = []
            with opponent.enabled(log):
                native = witness.replay_point(arena, clearance, row, role)
            scored = score_point(row)
            if (scored["legal"] != native["stats"]["near"] or scored["answered"] != native["stats"]["answered"]
                    or not native["clearance"]["clear"]):
                raise ValueError("Independent point replay disagreed or penetrated CAD")
            receipts.append(dict(native, source=str(f), source_sha256=_hash(f), independent=scored,
                                 stream=i, point_index=row["point_index"]))
    result = dict(plan_sha256=_hash(PLAN), same_assigned_serve=matched,
                  exact_same_first_incoming=bool(matched and receipts[0]["independent"]["incoming"]
                                                 and receipts[0]["independent"]["incoming"]
                                                 == receipts[1]["independent"]["incoming"]),
                  selection=selection, points=receipts)
    _write(path, result)
    return result


def reissue(core, pooled=False):
    os.sched_setaffinity(0, {core})
    data = grade()
    if pooled:
        item = select_pooled_pair(data, extension())
        if item is None:
            return None
        _, a, b = item
        selection = ("Largest single-point pooled gain over the exact same incoming as TT487, "
                     "at least three gained and five scored. Post-hoc illustrative witness only.")
        return prove_point_pair(a, b, True, selection, ROOT/"independent-native-pooled-pair.json")
    a, b, matched = select_pair(data)
    selection = ("Highest individually paid phased point; ties by answered count then sealed order. "
                 "Strongest extant control on same assigned stream and serve; if never reached "
                 "that serve, use the stream's starting incumbent point and label unmatched.")
    return prove_point_pair(a, b, matched, selection, ROOT/"independent-native-pair.json")


def film(core, pooled=False):
    """Optional original-speed command-only render, after native/CAD certification."""
    from .tt482_comparison_film import render_pairs

    os.sched_setaffinity(0, {core})
    suffix = "-pooled" if pooled else ""
    proof = ROOT / f"independent-native{suffix}-pair.json"
    data = _read(proof)
    if not data["same_assigned_serve"] or not data["exact_same_first_incoming"]:
        raise ValueError("Cannot advertise a same-arrival comparative film")
    records, order = [], []
    titles = {"phased": "Phase-conditioned", "residual": "Incumbent", "pooled": "Pooled"}
    for mode, receipt in zip(("trained", "base"), data["points"], strict=True):
        f = Path(receipt["source"])
        if _hash(f) != receipt["source_sha256"]:
            raise ValueError("Different verified physical tape")
        tape = _read(f)["points"][receipt["point_index"]]
        order.append(titles[receipt["role"]])
        records.append(dict(id=receipt["id"], role=mode, value=receipt["stats"]["near"],
                            points=[dict(shot=tape["shot"], card=tape["card"], game=tape)]))
    render_pairs(records, [records[0]["id"]], ROOT / f"independent-pair{suffix}.mp4",
                 tuple(reversed(order)), ROOT / f"independent-film{suffix}.json", _hash(proof))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("corpus", "grade", "extension", "reissue", "film"))
    parser.add_argument("--core", type=int, default=1)
    parser.add_argument("--pooled", action="store_true", help="verify/render the strongest pooled gain")
    args = parser.parse_args()
    if args.stage in ("reissue", "film"):
        globals()[args.stage](args.core, args.pooled)
    else:
        globals()[args.stage]()
