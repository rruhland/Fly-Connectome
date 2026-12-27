"""CL1713. Read-only paired information audit of earlier and later decisions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from .exposure_shape_score import ROOT, METHODS, RESULTS, VIEWS, TICK, extract

OUTPUT = ROOT / "pairs.json"


def timely(lead, prediction):
    return (lead >= 100 and prediction["presence"] >= .5 and prediction["forecast_s"] >= .1
            and abs(lead - prediction["forecast_s"] * 1000) <= TICK * 1000)


def compare(trials, vectors, key):
    stick, weak, lively = trials
    a, b = weak["lead_ms"], lively["lead_ms"]
    assert weak["read"] == lively["read"] == stick["read"]
    assert a < b and b - a > 2 * TICK * 1000
    x, y = weak["modes"][key], lively["modes"][key]
    predicted = (y["forecast_s"] - x["forecast_s"]) * 1000
    avg = .5 * (y["forecast_s"] + x["forecast_s"])
    common = [dict(r, forecast_s=avg) for r in (x, y)]
    original = [timely(a, x), timely(b, y)]
    assert original == [x["good"], y["good"]]
    same = np.array_equal(vectors[1][key], vectors[2][key])
    return dict(actual_ms=b-a, predicted_ms=predicted, ordered=predicted > 0,
                opportunity=a >= 100, original=sum(original), both=all(original),
                complete=all(original) and not stick["modes"][key]["call"],
                swapped=int(timely(a, y)) + int(timely(b, x)),
                pooled=int(timely(a, common[0])) + int(timely(b, common[1])),
                identical=same, all_identical=same and np.array_equal(vectors[0][key], vectors[1][key]),
                both_accurate=abs(x["error_ms"]) <= TICK * 1000 and abs(y["error_ms"]) <= TICK * 1000)


def audit(rows, films, step):
    if len(films) != len(rows) or len(films) % 3:
        raise ValueError("Incomplete triples")
    groups = []
    for i in range(0, len(rows), 3):
        trials = rows[i:i+3]
        if [r["coefficient"] for r in trials] != [0., .49, .72]:
            raise ValueError("Unexpected material order")
        vectors = []
        for trial, film in zip(trials, films[i:i+3], strict=True):
            assert all(trial[k] == film[k] for k in ("room", "offer", "coefficient"))
            assert (trial["room"], trial["offer"]) == (trials[0]["room"], trials[0]["offer"])
            obs = extract(film["side"], film["wrist"])[step]
            assert obs["read"] == trial["read"]
            vectors.append(obs["vectors"])
        groups.append(dict(room=trials[0]["room"], offer=trials[0]["offer"],
                           modes={k: compare(trials, vectors, k) for k in METHODS}))
    summary = {}
    for key in METHODS:
        records = [g["modes"][key] for g in groups]
        totals = {k: sum(r[k] for r in records) for k in records[0] if not k.endswith("_ms")}
        summary[key] = dict(**totals,
                            mean_actual=mean(r["actual_ms"] for r in records),
                            median_predicted=median(r["predicted_ms"] for r in records))
    return dict(summary=summary, groups=groups,
                median_lead=median(r["lead_ms"] for r in rows if r["active"]),
                median_offset=median(r["offset_ms"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    data = json.loads(RESULTS.read_bytes())
    films = [r for r in json.loads(gzip.decompress(VIEWS.read_bytes()))["views"] if r["room"] >= 10]
    result = {k: audit(data[k]["trials"], films, i) for i, k in enumerate(("near", "next"))}
    files = (Path(__file__), ROOT / "PAIRS.md", RESULTS, VIEWS)
    result["pins"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if parser.parse_args().record:
        with OUTPUT.open("x") as f:
            f.write(text)
    elif text != OUTPUT.read_text():
        raise ValueError("Different audit")
    for k in ("near", "next"):
        print(k, result[k]["summary"])
