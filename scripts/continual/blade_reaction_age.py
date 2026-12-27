"""CL1901. Estimate camera delay from earlier observed motion, then score detection."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

import numpy as np

from . import blade_reaction_score as score
from .blade_reaction import ROOT, roster

FILE = ROOT/"age.json"
RULES = ("40", "carry", "latest", "reverse", "exact")


def lesson(detections, readings):
    active = next((g["gate"]["read"] for g in detections if g["gate"]["verified"]), None)
    visible = [d for d in detections if active is not None and d["gate"]["read"] >= active and d["face"]]
    if len(visible) < 5:
        return np.zeros(2)
    t = np.array([d["gate"]["stamp"] for d in visible])
    # The paddle disk spans 76 mm in radius. The track estimates its pixel radius.
    height = -76.*np.array([d["face"][1] for d in visible])/np.median([d["face"][2] for d in visible])
    z = [score.projected(readings, t-v, readings[-1][0]) for v in (.035, .040, .045)]
    if any(a is None for a in z):
        return np.zeros(2)
    slope = (z[2]-z[0])/.010
    slope -= slope.mean()
    return np.array([slope@(height-z[1]), slope@slope])


def seconds(stat):
    return np.clip(.040+stat[0]/(stat[1]+200.**2), .010, .070)


def view(detections, encoders, previous, latest):
    lag, recent = seconds(previous), seconds(latest)
    offsets = dict(carry=lag, latest=recent, reverse=.080-lag)
    cue = score.observe(detections, encoders, {k:lambda t,d=d:t-d for k,d in offsets.items()})
    return offsets, cue


def record(panel, i, reaction, previous, latest, files):
    folder = ROOT/panel if reaction else ROOT.parent/(
        "cl1884_short_flight" if panel == "short" else "cl1882_depth_rescue")
    path = folder/"online"/f"active-{i}.json.gz"
    cost = path.with_name(f"cost-active-{i}.json")
    files.extend([path, cost])
    film, = json.loads(gzip.decompress(path.read_bytes()))
    enc = [(t["obs"]["now"], t["encoder"]) for t in film["trace"]]
    det = film["detections"]
    offsets, cue = view(det, enc, previous, latest)
    update = lesson(det, enc)
    if cue:
        # Exposure receipts remain confined to the after-the-fact check.
        mids = {t:(a+b)/2 for t, _, a, b in json.loads(cost.read_bytes())["receipts"][0]}
        check = score.observe(det, enc, {"exact":lambda stamps:np.array([mids[t] for t in stamps])})
        cue["estimate"]["exact"] = check["estimate"]["exact"]
    return dict(seed=film["seed"], slot=i%4, panel=panel, history=panel+str(i//4),
                reaction=reaction, lag=offsets, cue=cue, lesson=update)


def metrics(rows):
    subset = [r for r in rows if r["cue"] and all(r["cue"]["estimate"][k] is not None for k in RULES)]
    out = {}
    for k in RULES:
        false, missed, disagree = 0, 0, 0
        errors = {}
        for r in subset:
            x = r["cue"]["estimate"]
            flag = x[k] >= 1.
            false += int(flag and not r["reaction"])
            missed += int(not flag and r["reaction"])
            disagree += int(flag != (x["exact"] >= 1.))
            group = r["history"]
            errors[group] = errors.get(group, 0)+int(flag != r["reaction"])
        out[k] = dict(false=false, missed=missed, total=false+missed, disagreement=disagree, errors=errors)
    return dict(offers=len(rows), readable=len(subset), rules=out)


def main():
    files = [ROOT/"AGE.md", Path(__file__), Path(score.__file__)]
    rows = []
    for reaction in (False, True):
        for panel, i in roster():
            if i >= 24:
                continue
            if i%4 == 0:
                previous, latest = np.zeros(2), np.zeros(2)
            item = record(panel, i, reaction, previous, latest, files)
            rows.append(item)
            latest = item["lesson"]
            previous += latest
    output = dict(rows=rows, stages=[metrics([r for r in rows if r["slot"] == j]) for j in range(4)],
                  later=metrics([r for r in rows if r["slot"] > 0]),
                  pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    raw = json.dumps(output, allow_nan=False, default=lambda x:x.tolist(), indent=2)+"\n"
    if FILE.exists():
        assert raw == FILE.read_text()
    else:
        with FILE.open("x") as f:
            f.write(raw)
    print(output["later"])


if __name__ == "__main__":
    main()
