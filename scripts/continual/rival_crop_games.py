"""CL1996. Four serial CL1979 high starts and an unchanged full-camera verifier."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from . import rival_crop_native as job, rival_crop_optin as adapter

FOLDER = job.ROOT/"games"
APP = "ed18599a4657d40510dfc27da83691b7a0a4a3282efb5124d49caadc2110d2bd"
PHASES = ("pilot", "practice", "transfer")


def plans():
    for name, digest in (("PROTOCOL.md", job.PLAN), ("APPLICATION.md", APP)):
        if sha256((job.ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed protocol")
    for phase in PHASES:
        score = json.loads((job.ROOT/f"{phase}-msaa-score.json").read_bytes())
        if not score["passes"] or not all(score["gate"].values()):
            raise ValueError("Camera failed a prerequisite")


def identity(data):
    """Preserve all CL1979 fields other than host timings. Include original pins."""
    row = {k: v for k, v in data.items() if k not in ("cpu", "camera_pins")}
    g = row["game"] = {k: v for k, v in data["game"].items() if k != "overhead"}
    g["points"] = [{k: v for k, v in p.items() if k != "times"} for p in g["points"]]
    return job.fingerprint(row)


def path(i):
    return FOLDER/f"high-{i}.json.gz"


def sources():
    return adapter.sources() | {Path(__file__), Path(job.__file__), job.ROOT/"PROTOCOL.md",
                                job.ROOT/"APPLICATION.md"}


def play():
    from . import rival_combined_native as stock
    earlier = stock.earlier
    deck, practice, refs = earlier.roster()
    files = set(map(Path, refs))
    ready = stock.read(earlier.path("original", 0))["ready"]
    model = stock.library(files, "high")
    locked = stock.pins(files)
    extra = stock.pins(sources())
    FOLDER.mkdir()
    rows = []
    with adapter.enabled(), stock.court(ready) as (env, capture), stock.guard.supported() as missing:
        if capture.samples != 4:
            raise ValueError("Expected 4x MSAA")
        actor = earlier.player("original", practice)
        for i in range(4):
            before = earlier.state(actor, "original")
            n = len(missing)
            t = job.cpu()
            g = stock.game.launch(env, deck, i, ready, actor, model, capture, stock.policy.Controller)
            data = dict(i=i, role="high", deck=str(earlier.DECK), ready=ready, game=g, before=before,
                        after=earlier.state(actor, "original"), absent=missing[n:], pins=locked,
                        camera_pins=extra, cpu=job.cpu()-t)
            stock.game.write(path(i), data)
            trial = identity(stock.read(path(i)))
            original = identity(stock.read(stock.path("high", i)))
            rows.append(dict(i=i, transcript=trial, original=original, exact=trial == original,
                             score=g["returns"], points=len(g["points"]), samples=len(g["samples"]),
                             controls=sum(len(p["actions"]) for p in g["points"])))
            print(rows[-1], round(job.cpu(), 2), flush=True)
    env[2].S.M.WORLD[1].__exit__(None, None, None)
    with (FOLDER/"play.json").open("x") as out:
        json.dump(dict(rows=rows, cpu=job.cpu()), out, indent=2)
        out.write("\n")


def verify():
    from . import rival_combined_native as stock
    target = FOLDER/"witness.json"
    stock.witness.verify([path(i) for i in range(4)], stock.earlier.DECK, target)
    proofs = json.loads(target.read_bytes())["rows"]
    old = json.loads((stock.ROOT/"high.json").read_bytes())["rows"][:4]
    if job.fingerprint(proofs) != job.fingerprint(old):
        raise ValueError("Different full-camera verification")
    if not all(r["exact"] for r in json.loads((FOLDER/"play.json").read_bytes())["rows"]):
        raise ValueError("Different game transcript")


if __name__ == "__main__":
    if not __debug__ or len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Use one CPU with assertions enabled")
    sys.setrecursionlimit(7400)
    plans()
    {"play": play, "verify": verify}[sys.argv[1]]()
