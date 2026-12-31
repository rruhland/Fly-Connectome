"""CL2061. Paired comparison of lift forecasts from fixed records."""
import argparse
import json
from pathlib import Path

import numpy as np

from .flex_read61_study import DATA, ROOT, SCORES, delivery

OUT = ROOT/"summary.json"
FROZEN = SCORES.index("frozen")
ONLINE = SCORES.index("online")
SHIFT = 4


def points(rows, key, index):
    out = []
    for r in rows:
        if not r["active"]:
            continue
        which = r[key][index]
        if isinstance(index, int):
            which = [which]
        out.extend(x for x in which if x is not None)
    return out


def second(rows, key="far"):
    return points(rows, key, slice(1, 2))


def score(samples):
    if not samples:
        return dict(n=0)
    a = np.asarray(samples)
    target, pred = a[:, 2, None], a[:, SHIFT:]
    error = abs(target-pred)
    upward = target > 50.
    right = (pred > 50.) == upward
    return dict(n=len(a), up=int(upward.sum()),
                center_gap=float(abs(a[:, 2]-a[:, 3]).mean()),
                mae=error.mean(axis=0).tolist(), bias=(pred-target).mean(axis=0).tolist(),
                missed=(upward & ~right).sum(axis=0).tolist(),
                false=(~upward & ~right).sum(axis=0).tolist(),
                gained=(right & ~right[:, FROZEN, None]).sum(axis=0).tolist(),
                lost=(~right & right[:, FROZEN, None]).sum(axis=0).tolist(),
                closer=(error + 1.e-8 < error[:, FROZEN, None]).sum(axis=0).tolist(),
                farther=(error > 1.e-8 + error[:, FROZEN, None]).sum(axis=0).tolist())


def odds(rows):
    support = [r for r in rows if r["active"] and r["prior"]]
    if not support:
        return dict(n=0)
    delay = np.array([r["delay"] for r in support]) - np.array([r["age"] for r in support])[:, None]
    truth = np.argmax([r["label"] for r in support], axis=1)
    w = np.array([r["weights"] for r in support])
    return dict(n=len(support), age_bias=delay.mean(axis=0).tolist(),
                age_mae=abs(delay).mean(axis=0).tolist(),
                strongest=(w.argmax(axis=2) == truth[:, None]).sum(axis=0).tolist(),
                posterior=w[np.arange(len(w)), :, truth].mean(axis=0).tolist())


def panel(rows):
    usable = [r for r in rows if r["active"]]
    early = [r for r in usable if r["j"] < 4]
    late = [r for r in usable if r["j"] >= 4]
    def subset(key, threshold):
        return [r for r in usable if r[key] == threshold]
    gained = []
    rooms = []
    for i in range(8):
        detail = score(second(subset("i", i)))
        rooms.append(dict(i=i, n=detail["n"], mae=detail.get("mae"), delay=odds(subset("i", i))))
        omit = score(second([r for r in usable if r["i"] != i]))["mae"]
        gained.append(omit[FROZEN]-omit[ONLINE])
    return dict(active=len(usable), offers=len(rows),
                runs=[sum(r["score"] >= n for r in usable) for n in range(1, 5)],
                exposures=[int(v) for v in np.percentile([r["exposure"] for r in usable], [0, 50, 100])],
                accepted=sum(r["accepted"] for r in usable), odds=odds(usable),
                once=odds(subset("prior", 1)), changed=sum(r["onset"] is not None for r in usable),
                initial=score(second(subset("prior", 0))), early=score(second(early)),
                late=score(second(late)), primary=score(second(usable)),
                close=score(second(usable, "close")),
                later=score(points(usable, "far", slice(2, None))),
                later_close=score(points(usable, "close", slice(2, None))),
                windows=score(points(usable, "windows", slice(None))), by_room=rooms,
                leave_one_room_gain=gained)


def differences(records, left, right, which):
    pairs = []
    for ref, a, b in zip(records["teacher"], records[left], records[right], strict=True):
        assert (ref["i"], ref["j"]) == (a["i"], a["j"]) == (b["i"], b["j"])
        if not ref["active"]:
            continue
        def aligned(r):
            if "matched" in r:
                return r["matched"]
            return [None if x is None else [*x[:2], x[3], *x[3:]] for x in r["far"]]
        if which == "windows":
            x, y = a[which], b[which]
        else:
            if which == "triples" and ref["score"] < 3:
                continue
            cut = dict(second=slice(1, 2), later=slice(2, None), triples=slice(1, 4))[which]
            x, y = aligned(a)[cut], aligned(b)[cut]
        for m, n in zip(x, y, strict=True):
            if m is None:
                assert n is None
                continue
            assert m[:2] == n[:2] and m[SHIFT+FROZEN] == n[SHIFT+FROZEN]
            pairs.append((m, n))
    if not pairs:
        return dict(n=0)
    a, b = np.asarray(pairs).transpose(1, 0, 2)
    y = np.stack((a[:, 2], b[:, 2]))
    pred = np.stack((a[:, SHIFT:], b[:, SHIFT:]))
    change = y[1]-y[0]
    p = pred[1]-pred[0]
    flip = (y[1] > 50.) != (y[0] > 50.)
    large = abs(change) >= 50.
    both_right = ((pred > 50.) == (y[:, :, None] > 50.)).all(axis=0)
    return dict(n=len(a), crossed=int(flip.sum()), large=int(large.sum()),
                mean_abs_delta=float(abs(change).mean()),
                delta_mae=abs(p-change[:, None]).mean(axis=0).tolist(),
                both_on_cross=both_right[flip].sum(axis=0).tolist(),
                predicted_cross=((pred[0] > 50.) != (pred[1] > 50.)).sum(axis=0).tolist(),
                right_large=((change[:, None]*p > 1.e-8) & large[:, None]).sum(axis=0).tolist())


def report():
    raw = delivery.read(DATA)
    records = raw["records"]
    paired = {}
    for a, b in [("teacher", "swapped"), ("near", "far"), ("teacher", "age")]:
        paired[b] = {k: differences(records, a, b, k) for k in ("windows", "second", "later", "triples")}
    return dict(pins=delivery.pins({Path(__file__), DATA}), scores=raw["scores"], roles=raw["roles"],
                panels={k: panel(v) for k, v in records.items()}, paired=paired)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--record", action="store_true")
    write = args.parse_args().record
    result = report()
    if write:
        with OUT.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        assert result == json.loads(OUT.read_bytes())
    print(SCORES)
    for name, v in result["panels"].items():
        print(name, v["active"], v["primary"]["n"], np.round(v["primary"]["mae"], 1),
              np.round(v["leave_one_room_gain"], 1))


if __name__ == "__main__":
    main()
