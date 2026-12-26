"""CL1428. Score recorded optical evidence. No simulator import."""
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import wrist_support as observer

ROOT = Path("artifacts/cl1428_wrist_support")
POSITIVE = ("drop", "retreat", "nudge", "occluded", "lost")
METHODS = ("base", "fixed", "first", "refreshed", "shifted")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evaluate(r, cache):
    at = r["at"]
    evidence = None
    if at is not None:
        with np.load(cache/r.pop("key"), allow_pickle=False) as data:
            empty = data["empty"]
            assert sha256(empty.tobytes()).hexdigest() == r["empty"]
            evidence = observer.measure(empty, data["pictures"], r["stamps"], at)
    keep = dict(base=at is not None)
    for k in METHODS[1:]:
        keep[k] = observer.retained(evidence, k)
        assert not keep[k] or keep["base"]
    return dict(r, evidence=evidence, keep=keep)


def compare_pair(rows, cost_ms):
    """Find the first control read with visibly different offers."""
    a, b = (next(r for r in rows if r["kind"] == k) for k in ("lost", "coast"))
    differences = []
    for (w, t, p), (v, s, q) in zip(a["camera"], b["camera"], strict=True):
        assert (w, t) == (v, s)
        if p != q:
            differences.append(ceil((t+(.001 if w else .001*cost_ms))*30)/30)
    first = min(differences) if differences else None
    until = a["at"]
    same = until is not None and (first is None or first > until)
    if same:
        assert a["keep"] == b["keep"] and a["at"] == b["at"]
    return dict(seed=a["seed"], deadline=a["deadline"], first=first,
                grant=until, identical_at_grant=same, indistinguishable_before_arrival=(
                    first is None or first >= a["deadline"]))


def summarize(rows, method):
    good = [r for r in rows if r["kind"] in POSITIVE]
    bad = [r for r in rows if r["kind"] not in POSITIVE+("swap0",)]
    accepted = [r for r in good if r["keep"][method]]
    timely = [r for r in accepted if 0 <= r["at"] < r["deadline"]]
    errors = [r for r in bad if r["keep"][method]]
    return dict(offers=len(good), positive=len(accepted), timely=len(timely), negatives=len(bad),
                false=len(errors), hidden=sum(r["kind"] in ("hidden", "coast") for r in errors),
                substitutions=sum(r["kind"].startswith("swap") for r in errors),
                by_kind={k: sum(r["keep"][method] for r in rows if r["kind"] == k)
                         for k in sorted({r["kind"] for r in rows})},
                displaced=[[r["seed"], r["kind"]] for r in good
                           if r["keep"]["base"] and not r["keep"][method]],
                failures=[[r["seed"], r["kind"]] for r in errors])


def main(cache):
    t = process_time()
    info = json.loads((cache/"generation.json").read_text())
    for name, h in info["pins"].items():
        assert digest(Path(name)) == h, name
    for p in (Path(__file__), Path(observer.__file__)):
        info["pins"][str(p.resolve().relative_to(Path.cwd()))] = digest(p)
    cost = json.loads(Path("artifacts/cl857_host_delivery/calibration.json").read_text())["cutoff_ms"]
    panels = dict(archive=[], novel=[])
    paired = []
    for g in range(8):
        batch = json.loads((cache/f"group-{g}.json").read_text())
        for label in panels:
            rows = [evaluate(r, cache) for r in batch[label]]
            panels[label].extend(rows)
            if label == "archive":
                assert rows[0]["kind"] == "drop" and rows[-1]["kind"] == "swap0"
                for key in ("digests", "at", "evidence", "keep"):
                    assert rows[0][key] == rows[-1][key]
            else:
                paired.append(compare_pair(rows, cost))
    stats = {label: {k: summarize(rows, k) for k in METHODS} for label, rows in panels.items()}
    assert [len(rows) for rows in panels.values()] == [120, 64]
    d = dict(**info, panels=panels, stats=stats, paired=paired, score_cpu=process_time()-t)
    (ROOT/"results.json").write_text(json.dumps(d, allow_nan=False, sort_keys=True)+"\n")
    print(json.dumps(dict(stats=stats, paired=paired, render=info["render_cpu"], score=d["score_cpu"])))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
