"""CL1996. Recompute fixed-clock predictions and verify saved native evidence."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import rival_crop_games as games, rival_crop_score as score

job = games.job
SOURCE = Path("artifacts/cl1979_rival_combined")


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def check_pins(pins):
    if not pins or any(sha256(Path(k).read_bytes()).hexdigest() != v for k, v in pins.items()):
        raise ValueError("Changed pinned dependency")


def court():
    trial = read(games.FOLDER/"play.json")
    proof = read(games.FOLDER/"witness.json")
    check_pins(proof["pins"])
    reference = read(SOURCE/"high.json")["rows"][:4]
    if len(trial["rows"]) != 4 or job.fingerprint(reference) != job.fingerprint(proof["rows"]):
        raise ValueError("Missing complete game or full-view verification")
    for i, r in enumerate(trial["rows"]):
        observed = read(games.path(i))
        expected = read(SOURCE/f"high-{i}.json.gz")
        check_pins(observed["camera_pins"])
        check_pins(observed["pins"])
        if not (r["exact"] and r["transcript"] == r["original"] ==
                games.identity(observed) == games.identity(expected)):
            raise ValueError("Different controller transcript")
        g = expected["game"]
        if (r["i"], r["score"], r["controls"], r["samples"], r["points"]) != (
                i, g["returns"], sum(len(p["actions"]) for p in g["points"]),
                len(g["samples"]), len(g["points"])):
            raise ValueError("Inconsistent game totals")
    return dict(games=len(trial["rows"]), scores=[r["score"] for r in trial["rows"]],
                play_cpu=trial["cpu"], witness_cpu=proof["cpu"],
                **{k: sum(r[k] for r in trial["rows"]) for k in ("samples", "points", "controls")})


def snapshot(phase):
    raw = read(job.ROOT/f"{phase}-msaa.json")
    result = read(job.ROOT/f"{phase}-msaa-score.json")
    if raw["label"] != phase or raw["panel"] != (914 if phase == "transfer" else 909):
        raise ValueError("Unexpected sample")
    if raw["full_samples"] != 4 or raw["crop_samples"] != 4 or score.summarize(raw) != result:
        raise ValueError("Inconsistent camera comparison")
    original = read(score.previous.ROOT/"results.json.gz")
    ref = original["rows"]["transfer" if phase == "transfer" else "practice"]["rgb_4"]
    expected = [[i, pred] for i, _, pred in ref["predictions"] if i < raw["n"]]
    for (i, pred), r in zip(expected, result.pop("rows"), strict=True):
        if i != r["i"]:
            raise ValueError("Forecast assigned to wrong game")
        np.testing.assert_allclose(pred, r["full"], rtol=1e-12, atol=1e-12)
    frames = [f for g in raw["games"] for f in g["frames"]]
    for f in frames:
        if (f["reference_hash"] == f["crop_hash"]) != (f["pixels"] == 0):
            raise ValueError("Inconsistent pixel identity")
    for k in ("cpu", "wall"):
        result["setup_"+k] = raw["ready"][k]-raw["setup"][k]
        result["trial_"+k] = raw["end"][k]-raw["ready"][k]
        result["other_"+k] = result["trial_"+k]-sum(f[h][k] for f in frames for h in ("full", "crop"))
    for h in ("full", "crop"):
        result[h]["first_wall_ms"] = frames[0][h]["wall"]*1000
        result[h]["within_one_read"] = sum(f[h]["wall"] <= 1/60 for f in frames)
        result[h]["cpu_sum"] = sum(f[h]["cpu"] for f in frames)
    return result


def report():
    panels = {phase: snapshot(phase) for phase in games.PHASES}
    total = sum(p["total_cpu"] for p in panels.values())
    result = dict(panels=panels)
    if all(p["passes"] for p in panels.values()):
        games.plans()
        match = result["application"] = court()
        total += match["play_cpu"]+match["witness_cpu"]
    return dict(result, total_cpu=total)


if __name__ == "__main__":
    record = report()
    path = job.ROOT/"summary.json"
    if path.exists():
        if record != read(path):
            raise ValueError("Summary changed")
    else:
        with path.open("x") as out:
            json.dump(record, out, allow_nan=False, indent=2)
            out.write("\n")
    print(path, record["total_cpu"])
