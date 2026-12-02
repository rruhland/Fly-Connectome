"""Measure recovery position and subsequent stock search on natural later receipts."""
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from . import tt328_continuous_feedback as course
from . import tt330_ordinary_proof as benchmark
from . import tt39_recovery_audit as prior
from .tt19_view_full_game import digest_json
from .tt31_ready import centered
from .tt4_transfer_trial import _hash, _read, _write


ROOT = benchmark.ROOT / "later-body"


def at(query, times, positions):
    return np.array([np.interp(query, times, q) for q in positions.T])


def measure(arena, card, row, proofs, ready):
    arena.launch(row["shot"], card=card)
    arena.partner.reset(seed=card["seed"])
    times, joints = [float(arena.data.time)], [arena.joints[:5].copy()]
    for action in row["actions"]:
        arena.exchange(action, np.zeros(5))
        times.append(float(arena.data.time))
        joints.append(arena.joints[:5].copy())
    if (digest_json(arena.events) != digest_json(row["events"])
            or digest_json(arena.point_placements()) != digest_json(row["placements"])):
        raise ValueError("Action-only native replay diverged")
    times, joints = np.asarray(times), np.asarray(joints)
    qready = np.asarray(ready[:5])
    records = []
    offers = row["placements"]["delivered"]
    for previous, offer in zip(offers, offers[1:]):
        leg = offer["leg"]
        if not previous["near_landed"] or leg != previous["leg"] + 1:
            raise ValueError("Later feed did not follow its predecessor's actual legal return")
        far = offer["far_contact"]["time"]
        bounce = offer["near_bounce"]["time"]
        before = previous["near_contact"]["time"]
        own = offer["near_contact"]
        end = own["time"] if own else times[-1]
        pos = at(far, times, joints)
        post = at(bounce, times, joints)
        notes = [q for q in row["searches"] if far <= q["tick"]/60 < end]
        active = [q for q in notes if q.get("chosen")]
        robust = [q for q in active if q.get("robust") == 2]
        xyz = proofs[leg]["xyz"]
        records.append(dict(
            id=card["id"], leg=leg, xyz=xyz,
            low_middle=xyz[2] < 1.0 and abs(xyz[0]) <= .25,
            outcome="paid" if offer["near_landed"] else "touch_fault" if own else "untouched",
            previous_hit_to_far_s=far-before, far_to_bounce_s=bounce-far,
            far_joint_rad=pos.tolist(), at_far_max_error_rad=float(max(abs(pos-qready))),
            far_to_bounce_joint_change_rad=float(np.linalg.norm(post-pos)),
            first_search_after_far_s=notes[0]["tick"]/60-far if notes else None,
            searches=len(notes), accepted_searches=len(active), robust_searches=len(robust),
            **prior.readiness(times, joints, before, far, qready)))
    return dict(id=card["id"], score=[row["score"]["learner"], row["score"]["opponent"]],
                events_sha256=digest_json(arena.events), later=records)


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    base = _read(benchmark.ROOT / "pooled-stock.json")
    rows = []
    for src, meta in base["inputs"].items():
        path = Path(src)
        doc = _read(path)
        flight = (benchmark.ROOT / "stock.json.gz" if path.parent == course.ROOT
                  else path.parent / "coverage" / path.name)
        if _hash(path) != meta["tape"] or _hash(flight) != meta["replay"]:
            raise ValueError("Controller tape or spatial witness changed")
        games = _read(flight)["games"]
        with centered(doc["ready"]), course.origin.fast.enabled(), closing(course.STOCK.opponent.arena()) as arena:
            for card, row, evidence in zip(doc["cards"], doc["rows"], games, strict=True):
                if row["shot"]["id"] != card["id"] or evidence["id"] != card["id"]:
                    raise ValueError("Release order differs from the physical replay")
                receipt = ROOT / f"{card['id']}.json.gz"
                if receipt.exists():
                    saved = _read(receipt)
                    if saved["source_sha256"] != meta["tape"] or saved["events_sha256"] != digest_json(row["events"]):
                        raise ValueError("A saved game belongs to different frozen commands")
                else:
                    proofs = {q["leg"]: q for q in evidence["requests"] if q["delivery"]}
                    saved = measure(arena, card, row, proofs, doc["ready"])
                    saved["source_sha256"] = meta["tape"]
                    _write(receipt, saved)
                rows.extend(saved["later"])
    expected = base["exposures"] - sum(s[1] > 0 for s in base["scores"].values())
    if len(rows) != expected:
        raise ValueError("The later-ball census lost an offer")
    groups = defaultdict(list)
    for row in rows:
        groups["all_later"].append(row)
        if row["low_middle"]:
            groups["low_middle_" + row["outcome"]].append(row)
    stats = {}
    for label, group in groups.items():
        stats[label] = dict(
            shots=len(group), distinct_starts=len({r["id"] for r in group}),
            far_error_rad=np.quantile([r["at_far_max_error_rad"] for r in group], [0,.5,1]).tolist(),
            far_to_bounce_joint_change_rad=np.quantile([r["far_to_bounce_joint_change_rad"] for r in group],
                                                       [0,.5,1]).tolist(),
            had_search=sum(r["searches"] > 0 for r in group),
            accepted_candidate=sum(r["accepted_searches"] > 0 for r in group),
            robust_candidate=sum(r["robust_searches"] > 0 for r in group),
            missed_neutral=sum(r["first_neutral_s"] is None for r in group))
    _write(ROOT / "results.json", dict(source_sha256=_hash(benchmark.ROOT / "pooled-stock.json"),
                                       counts=stats, total_later=len(rows)))


if __name__ == "__main__":
    run()
