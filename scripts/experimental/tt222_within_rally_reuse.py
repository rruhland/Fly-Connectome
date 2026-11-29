"""Does the acquired TT216 learner improve from rewards inside a single real point?"""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numpy as np

from . import tt216_long_online_course as source
from . import tt212_shared_prefix as pair
from .tt19_view_full_game import digest_json
from .tt37_opponent import draw
from .tt4_transfer_trial import _hash, _read, _write
from .tt54_training_speedups import enabled

ROOT = Path("artifacts/tt222_within_rally_reuse")
PLAN = ROOT / "protocol.json"
worker = source.base.course.campaign.stream.learner
course, season = worker.course, worker.season
mpc = course.mpc
CAP = 240
STAGES = ("primary", "reserved")


def schedule():
    p = _read(PLAN)
    if _hash(source.PLAN) != p["source_plan_sha256"]:
        raise ValueError("The original TT216 assignment changed")
    s = _read(source.PLAN)
    if (p["ancestor_bank_sha256"] != s["bank"] or p["ancestor_label_sha256"] != s["labels"]
            or _hash(source.transfer.CACHE) != s["labels"]):
        raise ValueError("Changed ancestor archive")
    for stage, offset in zip(STAGES, (72, 144), strict=True):
        expected = [dict(position=i + 1, card=c) for i, c in enumerate(s["practice"])
                    if offset <= i < offset + 12]
        if p[stage] != dict(points=expected, entrance=offset, through=offset+12):
            raise ValueError("TT222 roster is not the frozen 12 consecutive native assignments")
    return p, s


def snapshot(age):
    native = source.ROOT / f"live-{age}.json.gz"
    bank = native.with_suffix("").with_suffix(".npz")
    if not (native.exists() and bank.exists()):
        raise RuntimeError(f"Await immutable TT216 practice-{age} document and bank")
    doc = _read(native)
    if (len(doc["rows"]) != age or doc["checkpoint_sha256"] != _hash(bank)
            or doc["mode"] != "live" or doc["variant"] != "elastic"
            or doc["budget"] != 28 or doc["cap"] != CAP):
        raise ValueError(f"Different or incomplete immutable native checkpoint at {age}")
    return native, bank, doc


def verified_sources(stage):
    plan, original = schedule()
    spec = plan[stage]
    start_path, start_bank, start = snapshot(spec["entrance"])
    final_path, final_bank, block = snapshot(spec["through"])
    if start["cards"] != original["practice"] or block["cards"] != original["practice"]:
        raise ValueError("TT216 checkpoint assignments differ")
    if digest_json(start["rows"]) != digest_json(block["rows"][:spec["entrance"]]):
        raise ValueError("TT216 block rewrote the earned entrance history")
    expected_assets = dict(source_sha256=mpc.BANK, optical_sha256=course.OPTIC)
    if any(start[k] != _hash(f) or block[k] != _hash(f) for k, f in expected_assets.items()):
        raise ValueError("Changed carried sensors/controller")
    ancestor_bank = source.SOURCE.with_suffix("").with_suffix(".npz")
    if _hash(source.SOURCE) != original["source"] or _hash(ancestor_bank) != original["bank"]:
        raise ValueError("Changed TT216 ancestral learning checkpoint")
    if any(d["carry_sha256"] != original["source"] for d in (start, block)):
        raise ValueError("Source block used a different entrance skill")
    paths = [PLAN, source.PLAN, source.SOURCE, ancestor_bank, source.transfer.CACHE,
             start_path, start_bank, final_path, final_bank,
             mpc.BANK, course.OPTIC, course.PRACTICE, season.fresh.RISK, pair.native.CPP,
             Path(pair.__file__), Path(pair.__file__).with_suffix(".cpp"), Path(__file__)]
    input_hashes = {str(p): _hash(p) for p in paths}
    return spec, original, start_bank, start, final_bank, block, input_hashes


def reuse_history(rows):
    return (_read(source.transfer.CACHE) + source.base.examples(rows))[-source.base.CAPACITY:]


def stored(actor):
    return [dict(motion=m, query=q.tolist(), paid=p) for m, q, p in actor.uses.history]


def restore(actor, bank, expected_sha, after, labels):
    from ast import literal_eval
    if _hash(bank) != expected_sha:
        raise ValueError("Changed point-boundary acquired motors")
    with np.load(bank) as f:
        actor.serial = int(f["serial"])
        actor.priors.online.clear()
        actor.priors.online.extend(zip(f["states"], f["goals"], map(literal_eval, f["tags"]), strict=True))
    if actor.priors.digest() != after or digest_json(stored(actor)) != digest_json(labels):
        raise ValueError("Wrong acquired point-start motor or reuse-credit history")


def outcome(exact, i):
    return (bool(exact[i]["near_landed"]),
            bool(exact[i]["near_landed"] and i + 1 < len(exact) and exact[i+1]["near_bounce"]))


def relationships(active, frozen, card, stats):
    differences = [t for t, (a, b) in enumerate(zip(active["actions"], frozen["actions"]))
                   if pair.bits(np.asarray(a)) != pair.bits(np.asarray(b))]
    fork = differences[0] if differences else None
    if fork != stats.get("fork_tick") or (fork is None and len(active["actions"]) != len(frozen["actions"])):
        raise ValueError("Physical fork was not the first changed bounded command")
    paid = [e for e in active["events"] if e["kind"] == "legal_return" and e["side"] == 1][1:]
    if len(paid) != active["score"]["learner"]:
        raise ValueError("Opening was counted as an earned update")
    if fork is not None and (not paid or fork < paid[0]["step"]):
        raise ValueError("Identical learners diverged before their first physically paid update")
    for row in (active, frozen):
        for j, offer in enumerate(row["placements"]["requested"]):
            target, origin = draw(card, j, "random", None)
            if offer["target"] != list(target) or offer["draw"] != origin:
                raise ValueError("Control altered the powered opponent's draw")
    offers = [r["placements"]["delivered"] for r in (active, frozen)]
    same = []
    common_prefix = 0
    prefix = True
    for i, (u, v) in enumerate(zip(*offers)):
        if not u["near_bounce"] or not all(u[k] == v[k] for k in ("far_contact", "near_bounce")):
            prefix = False
            continue
        common_prefix += prefix
        a, b = (outcome(arm, i) for arm in offers)
        same.append(dict(leg=i, near_bounce_time_s=u["near_bounce"]["time"],
                         active_paid=a[0], frozen_paid=b[0], opponent_responds_active=a[1], opponent_responds_frozen=b[1]))
    return dict(first_fork_tick=fork, first_native_reward_tick=None if not paid else paid[0]["step"],
                common_offer_prefix=common_prefix,
                active_paid_before_fork=None if fork is None else sum(e["step"] <= fork for e in paid),
                active_own=active["score"]["learner"], frozen_own=frozen["score"]["learner"],
                active_opponent=active["score"]["opponent"], frozen_opponent=frozen["score"]["opponent"],
                active_offers=len(offers[0]), frozen_offers=len(offers[1]), common_offers=same)


@contextmanager
def frozen_stores(actor):
    # Keep the same controller and its seed/ordinary ref selection. These methods
    # are the only ways TT198 appends earned motors or registers actual use outcomes.
    with patch.object(actor.priors, "keep", lambda archive, tag: 0), patch.object(actor, "missed", lambda archive: None):
        yield


def comparable(row):
    return {**{k: v for k, v in row.items() if k not in ("runtime_cpu_s", "planner")},
            "planner": {k: v for k, v in row["planner"].items() if not k.endswith("_cpu_s")}}


def physical(stage, limit=None):
    spec, original, start_bank, start, final_bank, block, sources = verified_sources(stage)
    if stage == "reserved" and not report("primary")["replicate"]:
        raise ValueError("Frozen replication criterion did not pass")
    ready = block["ready"]
    if _read(mpc.BANK.with_suffix(".json"))["ready"] != ready:
        raise ValueError("TT216 original ready geometry differs")
    held = {c["id"] for c in original["practice"]}
    head = ROOT / stage
    head.mkdir(exist_ok=True, parents=True)
    completed = []
    previous_bank = start_bank
    previous_row = start["rows"][-1]
    previous_sha = start["checkpoint_sha256"]
    start_pos = spec["entrance"]
    for offset in range(start_pos, spec["through"]):
        receipt = head / f"point-{offset+1:03d}.json.gz"
        ck = head / f"active-{offset+1:03d}.npz"
        if not receipt.exists():
            break
        r = _read(receipt)
        if (r["inputs"] != sources or r["card"] != block["cards"][offset]
                or r["before_weights"] != previous_sha or r["active_weights"] != _hash(ck)
                or r["factual_sha256"] != digest_json(comparable(block["rows"][offset]))
                or r["factual_sha256"] != digest_json(r["active"])):
            raise ValueError("Changed checkpointed TT222 result")
        completed.append(r)
        previous_bank, previous_row, previous_sha = ck, r["active"], r["active_weights"]

    with np.load(mpc.BANK) as z:
        raw = mpc.DeepField(z, "local")
    with np.load(start_bank) as z:
        entrance_serial = int(z["serial"])
    def actor(labels):
        rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
        with patch.object(mpc, "Fragments", lambda f, e: course.Carried(f, e, practice=[course.PRACTICE], held=held)):
            return source.base.Player(mpc.BANK, raw, coverage=rank, variant="elastic", budget=28,
                                      prior_examples=labels)

    with enabled(), mpc.centered(ready):
        a = mpc.arena()
        resources = mpc.resources(a)
        try:
            start_i = len(completed)
            count = len(spec["points"]) if limit is None else min(len(spec["points"]), start_i + limit)
            for index in range(start_i, count):
                task = spec["points"][index]
                offset, card = task["position"] - 1, task["card"]
                factual = block["rows"][offset]
                if previous_row["memory"]["after"] != factual["memory"]["before"]:
                    raise ValueError("Broken source chronology")
                before_labels = reuse_history(block["rows"][:offset])
                expected_labels = reuse_history(block["rows"][:offset+1])
                actors = [actor(before_labels), actor(before_labels)]
                try:
                    for model in actors:
                        restore(model, previous_bank, previous_sha, factual["memory"]["before"], before_labels)
                        if model.serial != entrance_serial + index:
                            raise ValueError("Physical point-clock serial changed")
                    cp, wall = process_time(), perf_counter()
                    with frozen_stores(actors[1]):
                        (active, frozen), stats = pair.play(a, *resources, ready, card, factual["shot"],
                                                            raw, actors, course.OPTIC, CAP, fresh=mpc.arena)
                    cpu, elapsed = process_time()-cp, perf_counter()-wall
                    active, frozen = comparable(active), comparable(frozen)
                    historical = comparable(factual)
                    differences = [k for k, v in active.items() if digest_json(v) != digest_json(historical[k])]
                    if differences:
                        raise ValueError(f"Factual TT216 point {offset+1} changed {differences}")
                    if (digest_json(stored(actors[0])) != digest_json(expected_labels)
                            or digest_json(stored(actors[1])) != digest_json(before_labels)
                            or frozen["memory"]["before"] != frozen["memory"]["after"]
                            or frozen["memory"]["before"] != factual["memory"]["before"]):
                        raise ValueError("Intervention did not freeze exactly both new stores")
                    relation = relationships(active, frozen, card, stats)
                    ck = head / f"active-{offset+1:03d}.npz"
                    weights = course.save(actors[0], ck)
                    if index == len(spec["points"]) - 1 and weights != _hash(final_bank):
                        raise ValueError("Reconstructed active checkpoint differs byte-for-byte from TT216")
                    record = dict(position=offset+1, card=card, inputs=sources, factual_sha256=digest_json(active),
                                  before_weights=previous_sha, active_weights=weights, factual_exact=True,
                                  before_labels_sha256=digest_json(before_labels), active_labels_sha256=digest_json(expected_labels),
                                  active=active, frozen=frozen, causal=relation, work=stats, cpu_s=cpu, wall_s=elapsed)
                    _write(head / f"point-{offset+1:03d}.json.gz", record)
                    completed.append(record)
                    previous_bank, previous_row, previous_sha = ck, active, weights
                    print(stage, offset+1, card["id"], relation["active_own"], relation["frozen_own"],
                          relation["first_fork_tick"], round(cpu,3), flush=True)
                finally:
                    for model in actors:
                        model.close()
        finally:
            resources[0].close()
            a.close()
    return report(stage)


def report(stage):
    plan, _ = schedule()
    roster = plan[stage]["points"]
    head = ROOT / stage
    rows = []
    for p in roster:
        at = head / f"point-{p['position']:03d}.json.gz"
        if not at.exists():
            break
        x = _read(at)
        if not x["factual_exact"] or x["card"] != p["card"]:
            raise ValueError("Unexpected or non-factual TT222 row")
        rows.append(x)
    if not rows:
        raise RuntimeError("No TT222 games have been played")
    complete = len(rows) == len(roster)
    strata = Counter()
    work = Counter()
    deltas = []
    per_game = []
    speeds = dict(paired_cpu_s=0., paired_wall_s=0.)
    for row in rows:
        r, w = row["causal"], row["work"]
        net = r["active_own"] - r["frozen_own"]
        deltas.append(net)
        choices = [len(row[arm]["actions"]) for arm in ("active", "frozen")]
        work.update(dict(separate_physical_steps=sum(choices), separate_rgb=sum((n+1)//2 for n in choices)))
        work.update({k: v for k, v in w.items() if k != "fork_tick"})
        speeds["paired_cpu_s"] += row["cpu_s"]
        speeds["paired_wall_s"] += row["wall_s"]
        for k in ("active_own", "frozen_own", "active_opponent", "frozen_opponent"):
            strata[k] += r[k]
        strata["active_zeros"] += r["active_own"] == 0
        strata["frozen_zeros"] += r["frozen_own"] == 0
        strata["diverged_games"] += r["first_fork_tick"] is not None
        for q in r["common_offers"]:
            strata["common_incoming"] += 1
            strata["active_only_same_offer"] += q["active_paid"] and not q["frozen_paid"]
            strata["frozen_only_same_offer"] += q["frozen_paid"] and not q["active_paid"]
            strata["active_only_and_answered_same_offer"] += q["opponent_responds_active"] and not q["frozen_paid"]
            strata["frozen_only_and_answered_same_offer"] += q["opponent_responds_frozen"] and not q["active_paid"]
        per_game.append(dict(position=row["position"], release=row["card"]["id"], net=net,
                             **{k: v for k, v in r.items() if k != "common_offers"}, shared_arrivals=len(r["common_offers"])))
    total = sum(deltas)
    improved, harmed = sum(x > 0 for x in deltas), sum(x < 0 for x in deltas)
    leave_peak = total - max(0, *deltas)
    criterion = plan["replicate_if"]
    replicate = bool(complete and improved >= criterion["strictly_improved_independent_games_min"]
                     and total >= criterion["net_returns_min"]
                     and leave_peak >= criterion["net_returns_after_removing_largest_positive_game_min"])
    work["rendered_exposures_saved"] = work["separate_rgb"] - work["stereo_exposures"]
    work["native_physical_steps_saved"] = work["separate_physical_steps"] - work["physical_steps"] - work["headless_replay_steps"]
    result = dict(stage=stage, plan=_hash(PLAN), complete=complete, games=len(rows), scheduled=len(roster),
                  net=total, improved=improved, harmed=harmed, tied=len(rows)-improved-harmed,
                  net_without_largest_positive=leave_peak, replicate=replicate, endpoints=dict(strata),
                  workload=dict(work), **speeds, per_game=per_game)
    _write(ROOT / f"{stage}-results.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--report", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    out = report(a.stage) if a.report else physical(a.stage, a.limit)
    print({k: v for k, v in out.items() if k != "per_game"}, flush=True)
