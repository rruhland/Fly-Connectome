"""Read-only census of decision and issued-reference leases in the twelve TT476 tapes."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import ceil
from pathlib import Path


ROOT = Path("artifacts/tt476_teacher_capacity")
HORIZON = 21
LEASE = 5
PREPARE = 3
HZ = 60


def census(root):
    ticks, searches, contacts = Counter(), Counter(), Counter()
    files = []
    plan = json.loads((root / "protocol.json").read_text())
    for i, card in enumerate(plan["assessment"]):
        tape = root / "teacher" / f"{i:03d}.json.gz"
        with gzip.open(tape, "rt") as file:
            row = json.load(file)["record"]
        if row["opponent_seed"] != card["seed"]:
            raise ValueError(f"{tape}: tape does not match the assigned seed")
        notes = {s["tick"]: s for s in row["searches"]}
        if len(notes) != len(row["searches"]):
            raise ValueError(f"{tape}: duplicate search clock")
        per_tick, per_search, time_series = Counter(), Counter(), {}
        start, ttl, mode, run, cold_accepted = None, 0, None, 0, False
        for k, z in enumerate(row["public_demonstration"]):
            if z["t"] != k:
                raise ValueError(f"{tape}: missing command clock {k}")
            x = z["x"]
            inward = x is not None and x[4] < -.9
            run = run + 1 if inward else 0
            temporal = run >= 7 and -.57 < x[1] < 1.35
            eligible = inward and -1.62 < x[1] < -.49 and x[2] > .77
            if x is not None and x[4] > .9:
                start, ttl, mode = None, 0, None
            if n := notes.get(k):
                # An expired issued lease can remain a candidate until age 20.
                warm = start is not None and k - start < HORIZON - 1
                accepted, source = n.get("chosen") is not None, n.get("chosen") or ""
                name = "warm_root_available" if warm else "no_warm_root"
                per_search.update({name: 1, name + "_accepted": accepted,
                                   name + "_robust_both": accepted and n["robust"] == 2})
                if accepted:
                    start, ttl, mode = k, LEASE, "accepted"
                    cold_accepted = not warm
                    per_search.update({"accepted": 1, "robust_both": n["robust"] == 2,
                                       "from_warm_or_derivative": source.startswith("warm"),
                                       "from_earned_or_derivative":
                                           source.startswith(("demo", "credited"))})
                    if not warm and source.startswith("warm"):
                        raise ValueError(f"{tape}: selected absent warm root at {k}")
                elif n.get("prepare") is not None:
                    start, ttl, mode = k, PREPARE, "prepare"
            leased = start is not None and 0 <= k - start < ttl
            changed = max(abs(a - b) for a, b in zip(z["teacher_ref"], z["base_ref"],
                                                     strict=True)) > 1e-9
            per_tick.update({
                "clocks": 1, "inward": inward, "search_eligible_before_cadence": eligible,
                "temporal_steps": temporal, "leased": leased,
                "leased_accepted": leased and mode == "accepted",
                "leased_preparation": leased and mode == "prepare",
                "eligible_leased": eligible and leased,
                "eligible_accepted_lease": eligible and leased and mode == "accepted",
                "inward_leased": inward and leased, "temporal_leased": temporal and leased,
                "changed_target": changed, "changed_target_leased": changed and leased,
                "changed_target_nonlease": changed and not leased,
            })
            time_series[k] = (leased, leased and mode == "accepted" and cold_accepted)
        actual = row["planner"]
        if (per_tick["leased"] != actual.get("screened_ticks", 0)
                or per_tick["temporal_steps"] != actual.get("temporal_inbound_steps", 0)
                or per_search["accepted"] != actual.get("accepted", 0)
                or sum(per_search[k] for k in ("warm_root_available", "no_warm_root"))
                   != len(notes)):
            raise ValueError(f"{tape}: reconstruction disagrees with archived diagnostics")
        for leg in row["placements"]["delivered"]:
            if hit := leg.get("near_contact"):
                # Action k is applied over (k/HZ, (k+1)/HZ].
                k = ceil(hit["time"] * HZ - 1e-7) - 1
                name = "paid" if leg.get("near_landed") else "fault"
                leased, cold = time_series[k]
                contacts.update({name: 1, name + "_contact_clock_leased": leased,
                                 name + "_contact_clock_cold_accepted_lease": cold})
                for j in range(max(0, k - 9), k + 1):
                    contacts.update({name + "_last_10_clocks": 1,
                                     name + "_last_10_leased": time_series[j][0]})
        ticks.update(per_tick)
        searches.update(per_search)
        files.append({"file": str(tape.relative_to(root)), "release": card["id"],
                      "sha256": sha256(tape.read_bytes()).hexdigest()})
    return {"files": files, "control_clocks": dict(ticks), "nominal_searches": dict(searches),
            "contact_clocks": dict(contacts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(census(args.root), indent=2, sort_keys=True))
