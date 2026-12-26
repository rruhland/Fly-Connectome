"""CL1496 follow-up. Do withheld actions also fail against the older motor?"""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from . import motion_alternative_transfer as probe
from .motion_alternative_transfer import ROOT, held, original


def failure(hits, n):
    if n[0] <= n[1]:
        return None
    k = int(n[1])+1
    old = hits[0, k]
    new = hits[1, k]
    assert old[0] > .05 and old[1] >= .045
    if not new[3]:
        reason = "no contact"
    elif new[0] <= .05 and new[1] < .045:
        reason = "both short"
    elif new[0] <= .05:
        reason = "speed"
    else:
        assert new[1] < .045
        reason = "rise"
    return dict(encounter=k+1, reason=reason, before=old.tolist(), after=new.tolist())


def summary(rows):
    n = np.array([r["runs"] for r in rows])
    lost = [r["loss"] for r in rows if r["loss"]]
    changed = [x for x in lost if x["after"][3]]
    return dict(hits=n.sum(0).tolist(), gained=int(np.maximum(0, n[:, 1]-n[:, 0]).sum()),
                displaced=int(np.maximum(0, n[:, 0]-n[:, 1]).sum()),
                failed=dict(Counter(x["reason"] for x in lost)),
                encounter=dict(Counter(str(x["encounter"]) for x in lost)),
                median={k:np.median([x[k][:2] for x in changed], axis=0).tolist()
                        for k in ("before", "after")} if changed else None)


def main():
    from . import sliding_impact as fork
    fit = ROOT/"results.json"
    src = original.ROOT/"public.json.gz"
    files = {Path(__file__), fit, src, ROOT/"FOLLOWUP.md", Path(probe.__file__)}
    trained = json.loads(fit.read_bytes())
    prefixes = json.loads(gzip.decompress(src.read_bytes()))
    reports = {}
    with fork.runtime() as sim:
        for panel in held.PANELS:
            path = original.history.ROOT/f"{panel}.json"
            files.add(path)
            old = json.loads(path.read_bytes())["rows"]
            fresh = []
            for g in range(4):
                path = held.ROOT/f"{panel}_vision_{g}.json"
                files.add(path)
                fresh.extend(json.loads(path.read_bytes())["rows"])
            rows = {"prior":[], "renewed":[]}
            saved = trained["experiments"][panel+"_vision"]["rows"]
            for a, b, s in zip(old, fresh, saved, strict=True):
                seed = str(a["seed"])
                assert a["seed"] == b["seed"] == s["seed"]
                f = trained["folds"][str(a["group"])]
                assert seed not in f["seeds"]
                models = {k:np.array(w) for k, w in f["weights"].items()}
                u, _ = probe.actions(prefixes[panel][seed], np.array(a["commands"][0]),
                                     a["lock"], a["length"], models)
                v = np.repeat(np.array(b["commands"][:1]), len(probe.METHODS), axis=0)
                for i, name in enumerate(probe.METHODS):
                    v[i, s["start"]:s["stop"], 1:4] += s["changes"][name]["pitch"]
                v[:, s["stop"]:] = v[:, s["stop"]-1:s["stop"]]
                for key, r, tape in (("prior", a, u), ("renewed", b, v)):
                    hits = sim(r["params"], tape)
                    runs = original.history.runs(hits)
                    if key == "renewed":
                        assert runs.tolist() == s["results"]["ordinary"]
                    rows[key].append(dict(seed=seed, runs=runs.tolist(), loss=failure(hits, runs)))
            reports[panel] = {k:dict(rows=v, stats=summary(v)) for k, v in rows.items()}
            print(panel, [summary(v) for v in rows.values()])
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    report = dict(data=reports, pins=pins, cpu=original.cpu_time())
    (ROOT/"losses.json").write_text(json.dumps(report, allow_nan=False)+"\n")
    print(report["cpu"])


if __name__ == "__main__":
    main()
