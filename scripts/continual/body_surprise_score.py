"""CL1867. Compare chronological forecasts, displaced wins and arm changes."""
import argparse
import gzip
import json

import numpy as np

from .body_surprise_trials import ROOT, check


def desk_sign(rows, role):
    y = np.array([np.diff(r["q"], axis=0)[2:6, 0] for r in rows])
    predicted = np.array([np.array(r["predictions"][role])[2:6, 0, 0] for r in rows])
    nominal = np.sign(np.floor(predicted+.5))
    return dict(third=predicted[:, 0], positive=(predicted[:, 0] >= .5).sum(),
                correct=(nominal == np.sign(y)).sum(0),
                mae=abs(predicted-y).mean(0), average=abs(predicted-y).mean())


def initial(rows):
    # Cumulative initial prediction with only the first write and no active receipts.
    w = np.array([r["memory"]["opening"] for r in rows])
    u = np.array([r["u"][0] for r in rows])
    p = np.cumsum(w[:, :, :8]*u[:, :, None]+w[:, :, 8:], axis=2)[:, 0, 2:6]
    y = np.array([np.array(r["q"])[3:7, 0] for r in rows])
    return dict(predicted=p, actual=y, mae=abs(p-y).mean(0),
                positive=(p >= .5).sum(0), correct=(np.sign(np.floor(p+.5)) == np.sign(y)).sum(0))


def windows(rows):
    def groups(name):
        schedule, j = r["schedule"], r["slot"]
        if name == "first":
            return j == 0
        if name == "second":
            return j == 1
        if name == "switch":
            return j == schedule.index("B")
        if name == "restored":
            return j == schedule.index("BA")+1
        if name == "repeat":
            return j > 0 and schedule[j] == schedule[j-1]
        if name == "table_back":
            return j >= schedule.index("BA")+1 and r["key"] != "other"
        if name in ("table", "other"):
            return (r["key"] == "other") == (name == "other")
        return True
    result = {}
    for name in ("all", "first", "second", "switch", "restored", "repeat", "table_back", "table", "other"):
        result[name] = []
        for r in rows:
            if groups(name):
                result[name].append(r)
    return result


def period(rows, physical=False):
    roles = list(rows[0]["predictions"])
    assert roles[0] == "full"
    groups = np.array([r["id" if physical else "group"] for r in rows])
    result = dict(n=len(rows), groups=len(set(groups)))
    for horizon in ("1", "2"):
        metrics = [v["metrics"][horizon] for v in rows]
        early = np.array([v["early"] for v in metrics])
        hit = early <= 1.+1.e-9
        margin = early-early[:, :1]
        omitted = np.stack([margin[groups != i].mean(0) for i in np.unique(groups)]) if len(
            set(groups)) > 1 else None
        summary = {}
        means = {k: np.mean([row[k] for row in metrics], axis=0) for k in metrics[0]}
        for j, key in enumerate(roles):
            summary[key] = dict(**{k: v[j] for k, v in means.items()},
                                better=(margin[:, j] > 1.e-8).sum(),
                                worse=(margin[:, j] < -1.e-8).sum(),
                                threshold=hit[:, j].sum(),
                                gained=(hit[:, 0] & ~hit[:, j]).sum(),
                                displaced=(hit[:, j] & ~hit[:, 0]).sum(),
                                omit=omitted[:, j].min() if omitted is not None else None)
        result[horizon] = summary
    if physical:
        result.update(sign={k: desk_sign(rows, k) for k in roles}, initial=initial(rows))
    return result


def memory(rows):
    decisions = []
    for r in rows:
        items = [d for d in rows if d["group"] == r["group"] and d["slot"] < r["slot"]]
        m = r["memory"]
        prob = np.array(m["probability"])
        origin = {d["memory"]["selected"]: d["body"] for d in items}
        match = np.array([origin.get(k) == r["body"] for k in m["keys"]])
        decisions.append(dict(new=prob[:6, -1], known=prob[:6, match].sum(1),
                              selected=m["selected"] == m["keys"][-1],
                              restored=origin.get(m["selected"]) == r["body"]))
    return decisions


def evaluate(data):
    real = data["desk"]
    desk = {key: period(group, True) for key, group in (
        ("first", real[:1]), ("previous", real[1:10]), ("first_changed", real[10:11]),
        ("later", real[10:]), ("after_one", real[11:]))}
    sim = {}
    for panel, values in data["panels"].items():
        decisions = memory(values)
        for r, d in zip(values, decisions, strict=True):
            r["diagnosis"] = d
        sim[panel] = {}
        for name, group in windows(values).items():
            stats = period(group)
            stats["routing"] = {k: np.mean([r["diagnosis"][k] for r in group], axis=0)
                                for k in group[0]["diagnosis"]}
            sim[panel][name] = stats
    d = desk["later"]
    signs, h = d["sign"], d["1"]
    decision = dict(positive=signs["full"]["positive"] >= 6,
                    signed=all(signs["full"]["mae"][0] < signs[k]["mae"][0] for k in ("plain", "copy")),
                    recursive=h["full"]["early"] <= .9*h["recursive"]["early"],
                    free=h["full"]["early"] < h["free"]["early"])
    for name, other in [("switch", "pooled"), ("switch", "erase"), ("repeat", "reset"),
                        ("restored", "latest")]:
        a = sim["combined"][name]["1"]
        decision[name+"_"+other] = a["full"]["early"] <= .9*a[other]["early"] and a[other]["omit"] > 0
    return dict(desk=desk, panels=sim, decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    report = evaluate(data)
    print(report["decision"])
    check("summary.json", report, args.record)


if __name__ == "__main__":
    main()
