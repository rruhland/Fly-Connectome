"""CL2034 acquisition on CL1979 and prequential prediction using simulated encoders."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import rival_reversal as arm


ROOT = Path("artifacts/cl2034_rival_reversal")
PLAN = ROOT / "PROTOCOL.md"
ARCHIVE = ROOT.parent / "cl2017_rival_guarded"
TRAIN = ROOT.parent / "cl1979_rival_combined"
PRIOR = ROOT / "prior.npz"


def pins(files):
    return {str(Path(p).resolve().relative_to(Path.cwd())): sha256(Path(p).read_bytes()).hexdigest()
            for p in sorted(map(Path, files))}


def games(folder, role, files):
    for i in range(24):
        path = folder / f"{role}-{i}.json.gz"
        files.add(path)
        yield json.loads(gzip.decompress(path.read_bytes()))["game"]


def learn():
    files = {PLAN, Path(__file__), Path(arm.__file__)}
    model = arm.fit(games(TRAIN, "joint", files))
    with PRIOR.open("xb") as f:
        np.savez(f, gram=model.gram, rhs=model.rhs, n=model.n)
    files.add(PRIOR)
    with (ROOT / "prior.json").open("x") as f:
        json.dump(dict(n=model.n, pins=pins(files), cpu=process_time()), f, indent=2)
        f.write("\n")


def prior(files):
    path = ROOT / "prior.json"
    proof = json.loads(path.read_bytes())
    assert pins(proof["pins"]) == proof["pins"]
    files.update([path, *map(Path, proof["pins"])])
    model = arm.Memory()
    with np.load(PRIOR) as d:
        model.gram, model.rhs, model.n = d["gram"], d["rhs"], int(d["n"])
    return model


def assess(rows):
    covered = [r for r in rows if r["sample"] and r["sample"]["target"] is not None]
    before = [r for r in covered if r["before"]]
    def errors(group):
        if not group:
            return {}
        return {name: float(np.mean([abs(r["sample"]["prediction"][name] - r["sample"]["target"])
                                     for r in group])) for name in group[0]["sample"]["prediction"]}
    return dict(n=len(rows), observed=len(covered), before=len(before), all_mae=errors(covered),
                pre_mae=errors(before), first_five=errors(before[:5]))


def evaluate(folder, panel, files):
    memory = arm.Histories(prior(files))
    records = []
    for i, game in enumerate(games(folder, panel, files)):
        offset = 0
        trials = {r["cue"]: r for r in game["trials"] if "cue" in r}
        available = -1
        for p in game["points"]:
            requests = [r for r in game["requests"] if offset <= r["tick"] < offset+len(p["obs"])]
            for j, r in enumerate(requests):
                label = trials.get(r["tick"], {})
                if label.get("branch") != "rejoin":
                    continue
                t = r["tick"] - offset
                f = r["choice"]["f"]
                assert available < r["tick"]
                sample = memory.sample(i, f, p["obs"][t:], r["tick"])
                if sample and sample["target"] is not None:
                    available = sample["time"] + arm.HORIZON
                # Diagnostic only. Neither learner nor entry criterion uses these events.
                item = p["placements"]["delivered"][j]
                contact = item["near_contact"]
                gap = contact["time"]*60-t-arm.tick(f) if contact else None
                records.append(dict(index=[i,p["point_index"],j], sample=sample,
                    before=gap is None or gap > arm.HORIZON, gap=gap,
                    pending=label.get("trigger"), nominal=item["near_landed"]))
            offset += len(p["obs"])
    return records


def report(panel):
    files = set()
    rows = evaluate(ARCHIVE, panel, files)
    score = assess(rows)
    with (ROOT / f"encoder-{panel}.json").open("x") as f:
        json.dump(dict(rows=rows, score=score, cpu=process_time(), pins=pins(files)), f, indent=2)
        f.write("\n")
    print(score)
    for r in rows:
        s = r["sample"]
        if s and s["strength"]["constant"]:
            print(r["index"], r["nominal"], round(r["gap"] or 0, 2), r["pending"],
                  [round(s["strength"][n],3) for n in arm.ROLES], s["target"])


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        learn()
    else:
        report(sys.argv[1])
