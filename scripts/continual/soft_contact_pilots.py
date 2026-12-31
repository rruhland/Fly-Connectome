"""CL1959. Reused, explicitly non-evaluative release panels for model development."""
import json
from time import process_time
import argparse
import numpy as np

from . import field_court as c, field_drops as d, field_rates_score as a
from . import soft_contact as m, soft_contact_train as t


def pilot(x, path):
    fit = np.load(path)
    w = fit["weights"]
    if w.size != m.DIM:
        w = m.inherit(w)
    history = bool(fit["history"]) if path != t.PARENT else False
    parent = np.load(t.PARENT)["weights"] if fit.get("residual", False) else None
    score, (dense, u, active) = t.play(x, w, history=history, trace=True, parent=parent, reserve=fit.get("reserve", False), deferred=fit.get("deferred", False))
    y = c.Court(x.params)
    y.advance(u)
    rows = a.measured(dense, u, active, y.advance(np.repeat(u[:, -1:], 15, axis=1)))
    s = a.summary(rows)
    s["surrogate"] = float(score.mean())
    s["positions"] = np.array([v[r["start"]:r["start"]+22:3,1:4] for v,r in zip(u,rows)]).mean(axis=0).tolist()
    s["contacts"] = []
    for j in range(4):
        h = [r["hits"][j] for r in rows if len(r["hits"])>j and r["power"]>=j-1]
        if h:
            s["contacts"].append(dict(n=len(h), mean=np.mean(h,axis=0).tolist()))
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="*")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    files = ([t.ROOT/f"motor-{seed}.npz" for seed in args.seeds] if args.seeds else
             [t.PARENT, *sorted(t.ROOT.glob("motor-*.npz"))])
    t0 = process_time()
    rows = {}
    for group in ("desk", "soft"):
        x = d.draw(np.random.default_rng(195900), 384, 60, group)
        rows[group] = {}
        for path in files:
            s = rows[group][path.name] = pilot(x, path)
            print(group, path.name, round(s["surrogate"],3), s["first"], s["runs"], s["strict"],
                  "measured", np.round(s["measured"],2), "coast", round(s["coast"],2), flush=True)
            if group=="desk":
                print(np.rint(s["positions"]).astype(int).T)
                print(np.round([h["mean"][:5] for h in s["contacts"]],3))
    if args.save:
        with (t.ROOT/"pilots.json").open("x") as out:
            json.dump(dict(rows=rows,cpu=process_time()-t0), out, allow_nan=False)


if __name__ == "__main__":
    main()
