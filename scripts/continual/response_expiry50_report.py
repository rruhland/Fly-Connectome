"""CL2050. Matched sensor, strategy and adaptation effects from saved campaigns."""
import argparse
import gzip
import json
from pathlib import Path
from . import response_smooth43_report as earlier

ROOT = Path("artifacts/cl2050_response_expiry")
BASE = earlier.BASE
MODES = ("empirical_deferred", "empirical", "independent_deferred", "independent")
COMPARE = {"empirical_deferred": (BASE, "stock", "empirical", "independent_deferred", "empirical_deferred_frozen"),
           "empirical": (BASE, "stock", "independent", "empirical_frozen"),
           "independent_deferred": (BASE, "stock", "independent"),
           "independent": (BASE, "stock"), BASE: ("stock", BASE+"_frozen"),
           "empirical_deferred_frozen": ("empirical_frozen", BASE+"_frozen"),
           "empirical_frozen": (BASE+"_frozen",)}


def read(body):
    record = json.loads(gzip.decompress((ROOT/(body+".json.gz")).read_bytes()))
    assert record["body"] == body and record["seed"] == 501100
    histories = record["histories"]
    for name, rows in histories.items():
        assert len(rows) == 192
        for index, row in enumerate(rows):
            assert index == 24*row["j"]+row["i"]
            if name.endswith("_frozen"):
                assert row["before"] == row["after"]
            if index >= 24:
                assert row["before"] == rows[index-24]["after"]
            hits = row["hits"][:len(row["clearance"])]
            for key, bound in (("combined", .045), ("combined50", .050)):
                assert earlier.grade.streak(hits, row["clearance"], bound) == row[key]
            assert row["combined"] <= row["power"] and row["combined50"] <= row["strict"]
            assert len(row["repetition"]) == max(0, row["end"]-row["start"])
    return histories, record["distinct"]


def evaluate(body):
    history, n = read(body)
    stages = {key: {role: earlier.summarize([r for r in rows if r["j"] in visits])
                    for role, rows in history.items()} for key, visits in earlier.PHASES.items()}
    for i, group in enumerate(("weak", "lively", "nonlinear", "dissipative")):
        stages[group] = {k: earlier.summarize([r for r in rows if r["i"] % 4 == i])
                         for k, rows in history.items()}
    paired = {k: {ref: earlier.contrast(history[k], history[ref]) for ref in controls}
              for k, controls in COMPARE.items()}
    return dict(stages=stages, distinct=n, comparisons=paired)


def retain(a, b, matched):
    return dict(openings=a["combined"][1] >= .95*b["combined"][1],
                pairs=a["combined"][2] >= .90*b["combined"][2],
                triples=a["combined"][3] >= .85*b["combined"][3],
                stricter=a["combined50"][2] >= .85*b["combined50"][2],
                measured=a["measured"][3] <= .9*b["measured"][3],
                coast=a["coast"] <= .9*b["coast"],
                jerk=a["measured"][2] <= 1.05*b["measured"][2],
                speed=matched["matched_n"] >= 80 and matched["early"][0][3] <= 1.05*matched["early"][1][3])


def decision(panels):
    checks = {}
    for key, panel in panels.items():
        comparisons = panel["comparisons"]
        rows = panel["stages"]["all"]
        for mode in MODES:
            checks.setdefault(mode, {})[key] = retain(rows[mode], rows[BASE], comparisons[mode][BASE])
        contrasts = {"sensor_immediate": ("empirical", "independent"),
                     "sensor_deferred": ("empirical_deferred", "independent_deferred"),
                     "strategy_independent": ("independent_deferred", "independent"),
                     "strategy_empirical": ("empirical_deferred", "empirical")}
        for mode in ("empirical", "empirical_deferred", BASE):
            contrasts[mode+"_online"] = (mode, mode+"_frozen")
        for label, (mode, ref) in contrasts.items():
            d = comparisons[mode][ref]["combined"]
            checks.setdefault(label, {})[key] = dict(robust=d["omitted"] > 0,
                                                     openings=d["gained"][0] >= d["lost"][0])
    return dict(checks=checks, passed={k: all(all(v.values()) for v in vals.values())
                                      for k, vals in checks.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    panels = {name: evaluate(name) for name in ("test", "desk")}
    for body, panel in panels.items():
        for key, row in panel["stages"]["all"].items():
            print(body, key, row["combined"], row["combined50"], row["measured"], row["coast"])
    result = dict(panels=panels, decision=decision(panels))
    print(result["decision"])
    path = ROOT/"summary.json"
    payload = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(payload)
    assert path.read_bytes() == payload


if __name__ == "__main__":
    main()
