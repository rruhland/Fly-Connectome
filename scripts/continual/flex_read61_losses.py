"""CL2061. Descriptive attribution on the original CL2057 triples only."""
import argparse
import json
from pathlib import Path

import numpy as np

from .flex_read61_study import DATA, ROOT, SCORES, law, delivery

FILE = ROOT/"attribution.json"
RAW = law.ROOT/"responses.json.gz"
BASE = SCORES.index("frozen")+4
CARRY = SCORES.index("online")+4


def attribution():
    original = delivery.read(RAW)
    records = delivery.read(DATA)["records"]
    tables = original["records"]["joint"]["factorial"]
    k = original["design"].index([1, 0, 0, 0, 0])
    order = {h: sorted((r for r in records[h] if r["active"]), key=lambda r: (r["i"], r["j"]))
             for h in ("teacher", "swapped")}
    counts, detail = {}, []
    for a, b, x, y in zip(tables[0], tables[k], order["teacher"], order["swapped"], strict=True):
        assert (x["i"], x["j"]) == (y["i"], y["j"])
        assert a["grades"][0] == x["score"] and b["grades"][0] == y["score"]
        if x["score"] < 3:
            continue
        assert y["score"] < 3 and len(b["hits"]) >= 4
        idx = y["score"]+1
        too_slow = b["hits"][idx][0] <= .05
        too_low = b["clear"][idx][1] < .045
        assert too_slow or too_low
        failure = "both" if too_slow and too_low else "speed" if too_slow else "clearance"
        name = f"hit{idx+1}_{failure}"
        counts[name] = counts.get(name, 0)+1
        by_hit = []
        for n in range(1, 4):
            def actual(z):
                h = z["hits"][n]
                return [1000*h[3], 1000*h[0], 1000*z["clear"][n][1]]
            u, v, matched = x["far"][n], y["far"][n], y["matched"][n]
            assert u[BASE] == matched[BASE]
            assert actual(a)[1] == u[2] and actual(b)[1] == v[2]
            by_hit.append([*actual(a), *actual(b), u[CARRY], v[CARRY], matched[CARRY], matched[3],
                           v[BASE]])
        detail.append(dict(i=x["i"], j=x["j"], prior=x["prior"], first=name, hits=by_hit))
    block = np.array([d["hits"] for d in detail])
    return dict(pins=delivery.pins({Path(__file__), RAW, DATA, ROOT/"ATTRIBUTION.md"}),
                first=counts, n=len(block),
                columns=["original_ms", "original_speed", "original_height",
                         "swapped_ms", "swapped_speed", "swapped_height",
                         "online_original", "online_swapped", "matched_online_swapped",
                         "matched_center_swapped", "frozen_swapped"],
                mean=block.mean(axis=0).tolist(),
                speed_fail=(block[:, :, 4] <= 50).sum(axis=0).tolist(),
                online_flags=(block[:, :, 7] <= 50).sum(axis=0).tolist(),
                matched_flags=(block[:, :, 8] <= 50).sum(axis=0).tolist(),
                frozen_flags=(block[:, :, 10] <= 50).sum(axis=0).tolist(), detail=detail)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--record", action="store_true")
    result = attribution()
    if args.parse_args().record:
        with FILE.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        assert result == json.loads(FILE.read_bytes())
    print(result["first"], result["speed_fail"], result["online_flags"],
          result["matched_flags"], result["frozen_flags"])
    print(np.round(result["mean"], 1))


if __name__ == "__main__":
    main()
