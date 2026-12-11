"""Score TT595's saved forecasts on randomized decisions, without running physics.

Use only the carry stream and update each baseline after scoring the current
draw. The target is the immediate outcome under exploration.
"""
import gzip
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2] / "artifacts" / "tt595_every_receive"


def visits(root, plan):
    digest = sha256(plan).hexdigest()
    for i, slot in enumerate(json.loads(plan)["chronology"]):
        with gzip.open(root / f"live-{i:03}-carry.json.gz") as stream:
            game = json.load(stream)
        if (game["i"], game["role"], game["complete"], game["protocol"]) != (
            i, "carry", True, digest
        ):
            raise ValueError(f"Unverified game {i}")
        for point in game["points"]:
            for visit in point["visits"]:
                yield slot["deck"], visit


def audit(root=ROOT):
    plan = (root / "protocol.json").read_bytes()
    prior = (root / "prior.json").read_bytes()
    # Readout.ident takes its prediction column order from the original JSON.
    if sha256(prior).hexdigest() != json.loads(plan)["pins"]["artifacts/tt595_every_receive/prior.json"]:
        raise ValueError("Unverified action order")
    actions = ["zero", *json.loads(prior)["arms"]]
    seen, paid = Counter(), Counter()
    rows = []
    faults = Counter()
    for deck, visit in visits(root, plan):
        decision = visit["choice"]
        if not visit["legal"]:
            faults[len(visit["observed"])] += 1
        if not decision["explore"]:
            continue
        arm = visit["arm"]
        if decision["used"] != arm:
            raise ValueError("Recorded decision and enacted action disagree")
        predicted = decision["predictions"][actions.index(arm)][0]
        legal = int(visit["legal"])
        # Same starting probability as TT595's untrained legal channel.
        pooled = (0.69 + paid.total()) / (1 + seen.total())
        by_arm = (0.69 + paid[arm]) / (1 + seen[arm])
        rows.append((deck, arm, legal, predicted, pooled, by_arm))
        seen[arm] += 1
        paid[arm] += legal

    def summarize(sample):
        return {
            "n": len(sample),
            "legal": sum(r[2] for r in sample),
            "mean_predicted": round(mean(r[3] for r in sample), 5),
            "brier": {
                label: round(mean((r[j] - r[2]) ** 2 for r in sample), 5)
                for j, label in enumerate(("tt595", "pooled", "per_action"), 3)
            },
        }

    return {
        "faults_by_exit_frame_count": dict(sorted(faults.items())),
        "randomized": summarize(rows),
        "by_deck": {d: summarize([r for r in rows if r[0] == d])
                    for d in dict.fromkeys(r[0] for r in rows)},
        "by_action": {a: summarize([r for r in rows if r[1] == a])
                      for a in actions if seen[a]},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
