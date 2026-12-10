"""Learn when a second exposure improves short-horizon optical agreement."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt537_dense_streaks as game
from . import tt542_retention_report as accounting
from . import tt542_shutter_retention as past
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt554_optical_arbitration")
MODEL = ROOT / "calibration.json"
DT = 1 / 60


def source(i):
    return game.ROOT / f"old-{i:02d}-shutter.json.gz"


def channel(base, extra):
    # Distinguish two visible events where an ordinary forecast may fail:
    # newly observed direction changes and large positional disagreements.
    if base[5] * extra[5] < 0 or base[4] * extra[4] < 0:
        return "turn"
    delta = np.linalg.norm(base[:3] - extra[:3])
    return "displaced" if delta > .01 else "ordinary"


def forecast_error(x, later):
    # Compare both candidates to the very same next real exposure.
    # Both extrapolate exactly one interval with constant observed velocity.
    return np.linalg.norm(x[:3] + DT * x[3:] - later[:3])


def fit():
    evidence = defaultdict(dict)
    for i in range(0, 8, 2):
        sample = _read(source(i))
        rows = sample["optical_rows"]
        groups = defaultdict(list)
        for r, nxt in zip(rows, rows[1:]):
            if not r["odd_used"] or r["base"] is None or nxt["t"] != r["t"] + 1:
                continue
            if nxt["stock_sample_age"] is None or abs(nxt["stock_sample_age"]) > 1.e-9 or nxt["base"] is None:
                continue
            x, y, z = (np.asarray(v) for v in (r["base"], r["used"], nxt["base"]))
            groups[channel(x, y)].append(forecast_error(x, z) - forecast_error(y, z))
        for group, diffs in groups.items():
            evidence[group][sample["id"]] = dict(n=len(diffs), median_gain_m=float(np.median(diffs)))
    allow = {}
    for group, releases in evidence.items():
        medians = [v["median_gain_m"] for v in releases.values()]
        allow[group] = bool(len(medians) >= 2 and np.median(medians) > .001)
    return dict(evidence=evidence, allow=allow)


def select(base, extra, accepted, allow):
    if not accepted:
        return False
    if base is None:
        return True
    return bool(allow.get(channel(base, extra), False))


def audit(model):
    values = defaultdict(list)
    counts = defaultdict(int)
    for i in range(1, 8, 2):
        for r in _read(source(i))["optical_rows"]:
            if not r["t"] % 2 or r["base"] is None:
                continue
            x = np.asarray(r["base"])
            if x[4] >= -1.1 or not -1.69 < x[1] < .9:
                continue
            y = np.asarray(r["used"])
            ok = select(x, y, r["odd_used"], model["allow"])
            truth = np.asarray(r["native_evaluation_only"])
            for name, estimate in (("stock", x), ("shutter", y), ("learned", y if ok else x)):
                values[name].append([np.linalg.norm(estimate[:3]-truth[:3]), np.linalg.norm(estimate[3:]-truth[3:])])
            counts["candidate"] += r["odd_used"]
            counts["learned"] += ok
    metrics = {k:np.mean(v, axis=0).tolist() for k,v in values.items()}
    # A held audit can reject the frozen pupil, never choose its coefficients.
    use = (0 < counts["learned"] < counts["candidate"] and
           metrics["learned"][0] <= metrics["stock"][0] and metrics["learned"][1] < metrics["stock"][1])
    return dict(n=len(values["stock"]), changed=dict(counts), mean_position_velocity_error=metrics, qualifies=use)


def calibrate():
    ROOT.mkdir(exist_ok=True)
    model = fit()
    model["test"] = audit(model)
    model["sources"] = {str(source(i)):_hash(source(i)) for i in range(8)}
    model["course"] = "First eight TT537 and first eight TT489 historical full streaks, with the original opponent and prescribed continuations. No score used in the optical fit. No extension if either median falls or immediate losses increase on retention."
    _write(MODEL, model)
    return model


class Arbitration(game.Shutter):
    learned = None

    def step(self, t, camera, q):
        base, x, observed, age, extra_age = super().step(t, camera, q)
        accept = select(base, x, observed, self.learned)
        if observed:
            self.count["admitted_innovation" if accept else "preserved_stock"] += 1
        return base, x if accept else base, accept, age, extra_age


def rollout(core, part, parts, extension=False):
    model = _read(MODEL)
    if not model["test"]["qualifies"] or model["sources"] != {str(source(i)):_hash(source(i)) for i in range(8)}:
        raise ValueError("Optical readout did not earn native assessment")
    game.C.worker([core])
    Arbitration.learned = model["allow"]
    start, stop = (8, 24) if extension else (0, 8)
    if extension:
        initial = _read(ROOT/"results.json")
        for panel in initial.values():
            if panel["learned"]["median"] < panel["stock"]["median"]:
                raise ValueError("First eight lost median")
        if initial["tt489"]["learned"]["zeros"] > initial["tt489"]["stock"]["zeros"]:
            raise ValueError("First eight lost retained opening")
    for i in range(start+part, stop, parts):
        for panel, plan in (("tt537", game.seal()), ("tt489", past.seal())):
            f = ROOT / f"{panel}-{i:02d}.json.gz"
            game_data = _read(f) if f.exists() else dict(model=_hash(MODEL), index=i, points=[], complete=False, returns=0)
            if game_data["model"] != _hash(MODEL):
                raise ValueError("Wrong optical readout")
            game.match.verify_stream(game_data, plan, i)
            with patch.object(game, "Shutter", Arbitration):
                while not game_data["complete"]:
                    if game_data["points"] and game_data["points"][-1]["reason"] == "timeout":
                        raise ValueError("An unresolved timeout cannot start a new point")
                    j = len(game_data["points"])
                    card, shot = game.match.serve(plan,i,j)
                    p = game.point("shutter",card,shot,j,game_data["returns"])
                    game_data["points"].append(p)
                    game_data.update(complete=p["reason"]=="arm_fault", returns=p["closing_count"])
                    game.match.verify_stream(game_data, plan, i)
                    _write(f, game_data)
                    if p["reason"]=="timeout":
                        raise ValueError("Unresolved timeout")
            print(panel, i, game_data["returns"], flush=True)


def report(extension=False):
    indices = range(24) if extension else range(8)
    out={}
    for panel, original, shutter in (("tt537",lambda i:game.dest(i,"stock"),lambda i:game.dest(i,"shutter")),
                                     ("tt489",past.stock,past.output)):
        stock, all_extra, learned = ([_read(fn(i)) for i in indices] for fn in
            (original, shutter, lambda i:ROOT/f"{panel}-{i:02d}.json.gz"))
        if not all(r["complete"] for r in learned):
            raise ValueError("Incomplete play")
        out[panel] = dict(stock=accounting.summary(stock), shutter=accounting.summary(all_extra),
                          learned=accounting.summary(learned), paired=[accounting.compare(a,b) for a,b in zip(stock,learned,strict=True)])
    _write(ROOT/("results-24.json" if extension else "results.json"),out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","play","report"))
    parser.add_argument("--core",type=int,default=3)
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    parser.add_argument("--extension",action="store_true")
    args=parser.parse_args()
    if args.stage=="fit":
        model=calibrate()
        print(model["allow"], model["test"],flush=True)
    elif args.stage=="play":
        rollout(args.core,args.part,args.parts,args.extension)
    else:
        report(args.extension)
