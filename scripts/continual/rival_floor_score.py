"""CL2010. Separate native game awards, local stability and signed distance."""
import json
from pathlib import Path

import numpy as np

from . import rival_floor_transfer as transfer
from .rival_floor_transfer import ROOT, native, pilot, dev, metrics

OUT = ROOT/"summary.json"


def changes(rows, original, current):
    result = dict(gains=[], displaced=[])
    for row, before, after in zip(rows, original, current, strict=True):
        if before != after:
            result["gains" if after else "displaced"].append(row["index"])
    return result


def check(panel, data, files):
    # Exhaust the verified archive, including every bypass and all previous losses.
    records = {tuple(r["index"]): r for r in data["rows"]+data["skipped"]}
    assert len(records) == len(data["rows"])+len(data["skipped"])
    prior = []
    for (_, p, t, m, _), events in transfer.inspect(panel, files):
        key = m["i"], m["p"], m["j"]
        row = records.pop(key)
        assert row["native"] == list(dev.audit.legal(p, m))
        assert row["branch"] == m["trial"]["branch"]
        if not row.get("results"):
            assert not events
            continue
        stock = row["results"]["stock"]
        tape, count = pilot.tape(p, t, m)
        n = min(len(stock["q"]), count)
        assert count == row["count"]
        np.testing.assert_array_equal(tape[:n], stock["tape"][:n])
        grade = stock["grades"][0]
        assert row["matched"] == ([grade["hit"], grade["win"]] == row["native"])
        assert row["matched"] or events
        if events:
            low = min(e["minimum"] for e in events)
            prior.append(dict(index=row["index"], runs=len(events), minimum=low))
            if not stock["clearance"]["truncated"]:
                np.testing.assert_allclose(low, stock["clearance"]["minimum"], rtol=0., atol=1.e-9)
        for k, result in row["results"].items():
            assert len(result["grades"]) == 3 and np.max(np.abs(result["tape"])) <= .8
            cad = result["clearance"]
            assert (cad["samples"] < count*8+1) == cad["truncated"]
            assert (cad["minimum"] < 0.) == bool(cad["negative"])
            if k != "stock" and k not in row["first"]:
                assert result == stock
    assert not records
    keys = pilot.KNOWN if panel == "development" else set(map(tuple, data["known"]))
    assert {tuple(v["index"]) for v in prior} == keys
    return prior


def stats(rows, role):
    results = [r["results"][role] for r in rows]
    ok = [r["clearance"]["minimum"] >= 0. for r in results]
    nominal = [r["grades"][0]["win"] for r in results]
    stable = [all(g["win"] for g in r["grades"]) for r in results]
    base = [r["results"]["stock"]["grades"] for r in rows]
    old = [r["native"][1] for r in rows]

    def indices(mask):
        return [r["index"] for r, flag in zip(rows, mask, strict=True) if flag]

    return dict(changed=sum(role in r["first"] for r in rows),
                hits=[sum(r["grades"][k]["hit"] for r in results) for k in range(3)],
                wins=[sum(r["grades"][k]["win"] for r in results) for k in range(3)],
                stable=sum(stable), clear_awards=sum(a and b for a, b in zip(ok, nominal, strict=True)),
                clear_stable=sum(a and b for a, b in zip(ok, stable, strict=True)),
                vs_recorded=changes(rows, old, nominal),
                vs_local=changes(rows, [g[0]["win"] for g in base], nominal),
                vs_stable=changes(rows, [all(s["win"] for s in g) for g in base], stable),
                samples=sum(r["clearance"]["samples"] for r in results),
                minimum=min(r["clearance"]["minimum"] for r in results),
                overlap=indices([not x for x in ok]),
                truncated=indices([r["clearance"]["truncated"] for r in results]))


def paired(rows, roles):
    """Include post-contact motion for the common duration of the original drive."""
    points = {k: [] for k in roles}
    for row in rows:
        n = min([row["count"]+1]+[len(row["results"][k]["q"]) for k in roles])
        assert n >= 4
        for k in roles:
            record = row["results"][k]
            points[k].append(dict(actions=record["tape"][:n-1],
                                  obs=[[None, None, q] for q in record["q"][:n]]))
    return {k: metrics.metrics.motion([dict(points=p)]) for k, p in points.items()}


def summarize(panel, role, data, files):
    prior = check(panel, data, files)
    rows, rest = data["rows"], data["skipped"]
    assert role == data.get("role", role)
    roles = ("stock", *dev.ROLES) if panel == "development" else ("stock", role)
    for r in rows:
        assert set(r["results"]) == set(roles)
    selected = ["stock", role]
    return dict(screened=len(rows)+len(rest), graded=len(rows), bypassed=len(rest),
                bypass_awards=sum(r["native"][1] for r in rest),
                recorded_hits=sum(r["native"][0] for r in rows),
                recorded_awards=sum(r["native"][1] for r in rows),
                mismatch=[r["index"] for r in rows if not r["matched"]],
                prior=prior, totals={k: stats(rows, k) for k in roles},
                approach=metrics.motion(rows, roles), drive=paired(rows, selected))


def analyze():
    files = {Path(__file__)}
    role = transfer.selected(files)
    original = metrics.trial.checked(pilot.PILOT, files)
    cpu = original["cpu"]+json.loads(dev.SELECTION.read_bytes())["cpu"]
    checks = original["checks"]
    report = dict(role=role)
    for panel in ("development", *transfer.PANELS):
        data = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
        if panel == "development":
            records = {tuple(r["index"]): r["results"] for r in data["rows"]}
            for row in original["rows"]:
                for k, record in row["results"].items():
                    assert record == records[tuple(row["index"])][k]
        report[panel] = summarize(panel, role, data, files)
        cpu += data["cpu"]
        checks += data["checks"]
    report.update(checks=checks, pins=native.pins(files), cpu=cpu+native.cpu())
    return report


if __name__ == "__main__":
    result = analyze()
    with OUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["role"], result["checks"], result["cpu"])
