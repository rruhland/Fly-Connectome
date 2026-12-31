"""CL2054. First-encounter mechanics and consecutive returns on saved histories."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from . import response_smooth43_report as prior

ROOT = Path("artifacts/cl2054_first_drive")


def read(body):
    record = json.loads(gzip.decompress((ROOT/(body+".json.gz")).read_bytes()))
    assert record["body"] == body and record["seed"] == 541100
    for histories in record["histories"].values():
        for role, rows in histories.items():
            assert len(rows) == 192
            for index, row in enumerate(rows):
                assert index == 24*row["j"]+row["i"]
                assert row["start"] == histories["original"][index]["start"]
                if row["active"]:
                    item = row["opening"]
                    assert item["cue"] == histories["original"][index]["opening"]["cue"]
                    assert item["proposal"] == row["command"][row["start"]][1:4]
                    if role == "original":
                        assert item["proposal"] == item["base"]
                if role == "frozen":
                    assert row["before"] == row["after"]
                if index >= 24:
                    assert row["before"] == rows[index-24]["after"]
                hits = row["hits"][:len(row["clearance"])]
                for metric, height in (("combined", .045), ("combined50", .050)):
                    assert prior.grade.streak(hits, row["clearance"], height) == row[metric]
    return record


def moved(row):
    """Has measured motion reached a half-count at a read strictly before first encounter?"""
    if not row["hits"]:
        return False
    k = np.flatnonzero(np.max(np.abs(row["observed_pitch"]), axis=1) >= .5)
    return bool(len(k) and k[0]/30. < row["hits"][0][3])


def ascent(rows):
    # First encounters within expiry, including late activations. Waits do not earn any return.
    valid = [r for r in rows if r["active"] and r["clearance"]]
    if not valid:
        return dict(n=0)
    action = np.array([r["opening"]["proposal"] for r in valid])
    hits = np.array([r["hits"][0] for r in valid])
    lift, rise, offset, t = hits[:, :4].T
    common = np.array([r["clearance"][0][1] for r in valid])
    before = t-np.array([r["start"]/30. for r in valid])
    return dict(n=len(valid), lead_ms=float(1.e3*np.median(before)), mean_action=action.mean(0).tolist(),
                before=sum(moved(r) for r in valid), upward=int((lift > .001).sum()),
                downward=int((lift < -.001).sum()), over50=int((lift > .05).sum()),
                first_both=int(((lift > .05) & (common >= .045)).sum()),
                mm=(np.array([lift, rise, common, offset, t]).mean(1)*1.e3).tolist())


def grade(rows):
    if not rows:
        return dict(n=0)
    result = prior.earlier.base.grade(rows, True)
    result["ascent"] = ascent(rows)
    return result


def contrast(a, b):
    result = prior.contrast(a, b)
    pairs = [(x, y) for x, y in zip(a, b) if x["clearance"] and y["clearance"]
             and x["active"] and y["active"]]
    common = np.array([[x["clearance"][0][1], y["clearance"][0][1]] for x, y in pairs])
    delta = common[:, 0]-common[:, 1]
    changed = [prior.grade.divergence(x, y) for x, y in pairs]
    result["ascent"] = dict(shared=len(pairs), delta_mm=float(1.e3*delta.mean()),
        more5=int((delta >= .005).sum()), less5=int((delta <= -.005).sum()),
        earlier_change=sum(t is not None and t/30. < y["hits"][0][3]
                           for t, (x, y) in zip(changed, pairs)),
        moved_gain=sum(moved(x) and not moved(y) for x, y in pairs),
        moved_loss=sum(not moved(x) and moved(y) for x, y in pairs))
    return result


def evaluate(body):
    archive = read(body)
    history = archive["histories"]
    p = history["paired"]["original"]
    e = history["earlier"]["original"]
    assert all(y["start"] <= x["start"] for x, y in zip(p, e))
    masks = {name: np.array([r["j"] in visits for r in e]) for name, visits in prior.PHASES.items()}
    masks.update(same=np.array([x["active"] and x["start"] == y["start"] for x, y in zip(p, e)]),
                 earlier=np.array([x["active"] and x["start"] > y["start"] for x, y in zip(p, e)]),
                 added=np.array([not x["active"] and y["active"] for x, y in zip(p, e)]))
    for i, name in enumerate(("weak", "lively", "nonlinear", "dissipative")):
        masks[name] = np.array([r["i"] % 4 == i for r in e])
    if body == "test":
        gain = np.tile(archive["impulse"], 8)
        masks["slower"] = gain < np.median(gain)
        masks["faster"] = ~masks["slower"]
    gates = {}
    for gate, histories in history.items():
        stages = {name: {k: grade([r for r, keep in zip(rows, use) if keep])
                         for k, rows in histories.items()} for name, use in masks.items()}
        comparisons = {k: contrast(histories["learned"], rows) for k, rows in histories.items()
                       if k != "learned"}
        gates[gate] = dict(stages=stages, comparisons=comparisons)
    return dict(gates=gates, distinct=archive["distinct"], impulse=archive["impulse"])


def decision(panels):
    results = dict(transfer={}, conditioning={}, online={})
    for body, panel in panels.items():
        block = panel["gates"]["earlier"]
        contrasts = block["comparisons"]
        a, b = [block["stages"]["all"][mode] for mode in ("learned", "original")]
        delta = contrasts["original"]["combined"]
        results["transfer"][body] = dict(pairs=delta["omitted"] > 0,
            openings=a["combined"][1] >= b["combined"][1], triples=a["combined"][3] >= b["combined"][3],
            strict=a["combined50"][2] >= b["combined50"][2], coast=a["coast"] <= 1.05*b["coast"],
            turns=a["measured"][3] <= 1.05*b["measured"][3], jerk=a["measured"][2] <= 1.05*b["measured"][2])
        results["conditioning"][body] = {k: contrasts[k]["combined"]["pairs"] > 0 for k in ("constant", "broken")}
        updates = contrasts["frozen"]["combined"]
        results["online"][body] = dict(pairs=updates["omitted"] > 0, openings=updates["gained"][0] >= updates["lost"][0])
    return dict(checks=results, raw=all(t["pairs"] for t in results["transfer"].values()),
                passed={k: all(all(v.values()) for v in a.values()) for k, a in results.items()})


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--record", action="store_true")
    args = arg.parse_args()
    panels = {name: evaluate(name) for name in ("test", "desk")}
    for name, panel in panels.items():
        for gate, group in panel["gates"].items():
            for k, row in group["stages"]["all"].items():
                x = row["ascent"]
                print(name, gate, k, row["combined"], row["combined50"], x["before"],
                      np.round(x["mm"][:3], 2), x["over50"], x["first_both"])
    output = dict(panels=panels, decision=decision(panels))
    print(output["decision"])
    payload = json.dumps(output, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    path = ROOT/"summary.json"
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(payload)
    assert path.read_bytes() == payload


if __name__ == "__main__":
    main()
