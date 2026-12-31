"""Paired Ready transfer of the two secondary range experiments."""
from dataclasses import replace
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import pitch_share127_range as comparison, pitch_share127_score as audit
from .pitch_share127_score import panel, fit, ROOT, prior

# The evaluation machinery carries the association on roles named carry/common.
# Both now have both directions. These names do not enter the action function.
ALIASES = ("carry", "common", "prior", "reset", "frozen")
LABEL = dict(zip(ALIASES, comparison.ROLES, strict=True))
ORIGINAL = panel.room


def room(mode, i):
    if mode == "desk":
        return ORIGINAL(mode, i)
    if mode != "range":
        raise ValueError("unknown paired mode")
    d = comparison.draw(2128500+i, True, 1, 8, True)
    scene = panel.base.source.play.sample.dev.cameras
    side = replace(scene.SIDE, process_s=.00481)
    def camera(j):
        return scene.Cameras(21285800+i*8+j, mode="proxy", side=side)
    return d.p[0].copy(), camera, [(None, False)]*8


def path(mode, i):
    return ROOT/f"range-{mode}-{i}.json.gz"


def evaluate(mode, checks):
    t = process_time()
    files = set()
    groups = {k: [] for k in comparison.ROLES}
    totals = {}
    for i in range(8):
        obj = dict(pins=checks, mode=mode, i=i, trials=panel.study(mode, i), cpu=0.)
        raw = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
        place = path(mode, i)
        if place.exists():
            assert json.loads(raw) == json.load(gzip.open(place))
        else:
            with place.open("xb") as f:
                f.write(gzip.compress(raw, compresslevel=6, mtime=0))
        items, count, _ = audit.audit(mode, i, files)
        for k, v in items.items():
            groups[LABEL[k]].extend(v)
        for k, v in count.items():
            totals[k] = totals.get(k, 0)+v
        print(mode, i, [sum(r["scores"][1] for r in g) for g in groups.values()],
              round(process_time()-t, 2), flush=True)
    summary = {k: audit.summary(g) for k, g in groups.items()}
    effects = {k: audit.paired(groups["widened"], v) for k, v in groups.items() if k != "widened"}
    assert not any(x["j"] == 0 for x in effects["reset"]["changes"])
    return dict(counts=summary, paired=effects, audit=totals, files=fit.src.pin(files))


def main():
    start = process_time()
    import cv2
    cv2.setNumThreads(1)
    muscles = comparison.load()
    policies = {k: muscles[v] for k, v in LABEL.items()}
    files = {Path(__file__), Path(panel.__file__), Path(audit.__file__), comparison.WEIGHTS,
             ROOT/"range.json", ROOT/"RANGE.md"}
    tests = {}
    checks = dict(files=fit.src.pin(files), previous=prior.pins())
    with patch.multiple(panel, learned=lambda: policies, path=path, room=room, ROLES=ALIASES,
                        pins=lambda: checks), patch.object(audit, "ROLES", ALIASES):
        for mode in ("desk", "range"):
            tests[mode] = evaluate(mode, checks)
    fit.src.write(ROOT/"transfer.json", dict(**tests, pins=checks, cpu=process_time()-start))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    main()
