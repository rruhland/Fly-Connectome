"""CL1860. Offline outcome audit on recorded commands and matched simulations."""
import argparse
from dataclasses import asdict
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import desk_transfer as fit

ROOT = Path("artifacts/cl1860_desk_transfer")
ARCHIVE = ROOT.parent / "cl1849_response_library/results.json.gz"
SOURCE = ("aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:"
          "artifacts/real_bouncing/desk65/readings.csv")
AXES = ("shoulder", "elbow", "wrist")
STEP = 360./4096.
SEED = 1860001


def inputs():
    raw = subprocess.check_output(["git", "show", SOURCE])
    pins = {SOURCE: sha256(raw).hexdigest()}
    for p in (ARCHIVE, ROOT / "PROTOCOL.md", Path(__file__), Path(fit.__file__),
              Path(fit.prior.__file__), Path("scripts/continual/response_library_sim.py")):
        pins[str(p.resolve().relative_to(Path.cwd()))] = sha256(p.read_bytes()).hexdigest()
    if pins[str(ARCHIVE)] != "9ca9307eecde097006c974b8d2103f164e040beb121565544c0e0e783236f9f8":
        raise ValueError("Expected archived table practice and comparison")
    source = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    for key in (SOURCE, "scripts/continual/response_library.py",
                "scripts/continual/response_library_sim.py"):
        if source["pins"][key] != pins[key]:
            raise ValueError("CL1849 source mismatch")
    rows = list(csv.DictReader(StringIO(raw.decode())))
    tapes, intervals = [], []
    for key, old in zip(range(41, 59), source["desk"]["rows"], strict=True):
        g = [row for row in rows if int(row["id"]) == key]
        def counts(prefix):
            return np.rint(np.array([[float(r[f"{prefix}_{a}_deg"]) for a in AXES]
                                     for r in g])/STEP)
        q = counts("enc")
        u = np.diff(counts("cmd")[:-1], axis=0, prepend=np.zeros((1, 3)))
        if key != old["id"] or q[0].any():
            raise ValueError("Expected ordered, relative recordings")
        np.testing.assert_array_equal(u, old["u"])
        np.testing.assert_array_equal(q, old["q"])
        intervals.extend(np.diff([float(r["read_ms"]) for r in g]))
        tapes.append(fit.Tape(u, q))
    if len(rows) != sum(len(t.q) for t in tapes) or min(intervals) <= 0:
        raise ValueError("Missing or misordered records")
    return tapes, np.array(source["models"]["broad"]), source, pins, dict(
        rows=len(rows), gaps_ms=np.percentile(intervals, [0, 50, 100]),
        wrote=sum(int(r["wrote"]) for r in rows))


def synthetic(real):
    """Imports the CL1849 simulation only to produce offline grading data."""
    from . import response_library_sim as sim
    rng = np.random.default_rng(SEED)
    waves = []
    for _ in range(8):
        law = sim.wave(*(rng.uniform(low, high, (3, 1)) for low, high in
                         ((.55, 2.3), (.1, 2.5), (.40, .94), (.76, 1.12))))
        waves.append([fit.Tape(*sim.actuate(t.u, law)) for t in real])
    bodies = [sim.hidden(rng, j % 2) for j in range(8)]
    servo = [[fit.Tape(t.u, sim.test_motion(law, t.u)) for t in real] for law in bodies]
    switch = [a[:10] + servo[(j+1) % len(servo)][10:14] + a[14:]
              for j, a in enumerate(servo)]
    return dict(wave=waves, servo=servo, switch=switch)


def hindsight(tapes, models):
    """Independent per-axis lower bounds given full knowledge of the outcomes."""
    x, y = fit.stack(tapes)
    wider = fit.extended(models)
    out = {}
    for name, limit in (("early", 5), ("all", None)):
        x, y = fit.stack(tapes, limit)
        rows = []
        for j in range(3):
            a, b, v = x[:, j], y[:, j], models[:, j]
            estimates = a @ v.T
            lo, hi = estimates.min(1), estimates.max(1)
            miss = b - np.clip(b, lo, hi)
            fits = {k: asdict(fit.solve(a, b, w)) for k, w in
                    [("mixture", v), ("delayed", wider[:, j]), ("free", None)]}
            rows.append(dict(fits=fits, y=b, lo=lo, hi=hi, miss=miss))
        out[name] = rows
    return out


def audit_metrics(audit):
    stats = {}
    for key, records in audit.items():
        def cost(role):
            return np.array([r["fits"][role]["objective"]/len(r["y"]) for r in records])
        miss = np.stack([abs(r["miss"]) for r in records])
        stats[key] = dict(n=miss.shape[1], free=cost("free"), mixture=cost("mixture"),
                          delayed=cost("delayed"), gap=cost("mixture")-cost("free"),
                          arbitrary=miss.mean(1), beyond_one=(miss>1.000001).sum(1),
                          beyond_two=(miss>2.000001).sum(1), worst=miss.max(1))
    return stats


def horizon(tape, predictions, h):
    delta = tape.q[h:]-tape.q[:-h]
    return {k: abs(v[:len(delta), h-1]-delta) for k, v in predictions.items()}


def evaluate(tapes, models, old=None):
    data = []
    for i, (tape, (fits, predictions)) in enumerate(
            zip(tapes, fit.chronological(tapes, models), strict=True)):
        if old is not None:
            ref = np.asarray(old["desk"]["rows"][i]["p"])
            for k, role in (("carry", "return"), ("reset", "reset"), ("recursive", "recursive")):
                np.testing.assert_allclose(predictions[k], ref[:, old["roles"].index(role)],
                                           atol=1.e-10, rtol=1.e-10)
        # Only the commands and encoder readings enter the predictors.
        data.append(dict(u=tape.u, q=tape.q, fits=fits, predictions=predictions))
    return data


def summarize(groups, indices, h):
    """Average in the order joints, decisions, movements, histories."""
    roles = tuple(groups[0][0]["predictions"])
    scores = {}
    errors, held = [], []
    for group in groups:
        history = []
        for i in indices:
            item = group[i]
            tape = fit.Tape(item["u"], item["q"])
            e = np.stack(list(horizon(tape, item["predictions"], h).values()))
            history.append(np.stack([e[:, 0], e[:, :5].mean(1), e.mean(1)]))
            if h == 1:
                held.append(e[:, tape.u == 0])
        errors.append(history)
    # History x movement x window x role x axis.
    errors = np.array(errors)
    by_axis = errors.mean((0, 1))
    early = errors[:, :, 1].mean(-1)
    if len(groups) == 1:
        units = early[0]
    else:
        units = early.mean(1)
    for j, role in enumerate(roles):
        margin = units[:, j]-units[:, 0]
        hit, base = early[:, :, j] <= 1.+1.e-9, early[:, :, 0] <= 1.+1.e-9
        scores[role] = dict(first=by_axis[0, j].mean(), early=by_axis[1, j].mean(),
                            axes=by_axis[1, j], all=by_axis[2, j].mean(),
                            omit=(margin.sum()-margin.max())/(len(margin)-1)
                            if len(margin) > 1 else None,
                            wins=(margin>1.e-8).sum(), losses=(margin< -1.e-8).sum(),
                            threshold=hit.sum(), gained=(base & ~hit).sum(),
                            displaced=(~base & hit).sum())
        if held:
            values = np.concatenate(held, axis=1)[j]
            scores[role].update(unchanged=values.mean() if len(values) else None, count=len(values))
    return scores


def summary(data):
    audits = {name: [audit_metrics(a) for a in rows] for name, rows in data["audits"].items()}
    contrast = audits["desk"][0]["early"]["gap"]
    largest = np.max([a["early"]["gap"] for s in ("wave", "servo") for a in audits[s]], axis=0)
    omissions = np.stack([a["early"]["gap"] for a in audits["omit"]])
    # The nominal gate and its sensitivity to losing a single activation are distinct.
    gates = dict(gap=(contrast >= .5) & (contrast > largest), max_synthetic=largest,
                 min_omission=omissions.min(0))
    windows = dict(first=[0], earlier=range(1, 10), later=range(10, 18),
                   change=[10], changed=range(10, 14), restored=[14], back=range(14, 18))
    forecast = {s: {label: {str(h): summarize(groups, indices, h) for h in (1, 2)}
                    for label, indices in windows.items()} for s, groups in data["histories"].items()}
    later = forecast["desk"]["later"]["1"]
    checks = {r: later["free"]["early"] <= .9*later[r]["early"] and later[r]["omit"] > 0.
              for r in ("mixture", "carry", "recursive", "reset")}
    checks["frozen"] = later["frozen"]["early"] > later["free"]["early"]
    gates.update(forecast=all(checks.values()), contrasts=checks)
    return dict(gates=gates, audits=audits, forecasts=forecast, pins=data["pins"], info=data["info"])


def run():
    real, models, old, pins, info = inputs()
    data = dict(pins=pins, info=info, audits={}, histories={})
    for name, groups in {"desk": [real], **synthetic(real)}.items():
        if name != "switch":
            data["audits"][name] = [hindsight(g[10:], models) for g in groups]
        if name == "desk":
            late = real[10:]
            data["audits"]["omit"] = [hindsight(late[:i]+late[i+1:], models) for i in range(8)]
        data["histories"][name] = [evaluate(g, models, old if name == "desk" else None)
                                   for g in groups]
        print(name, round(process_time(), 2), flush=True)
    return data, summary(data)


def encode(value, *, indent=None):
    return json.dumps(value, default=lambda a: a.tolist(), indent=indent, allow_nan=False).encode()+b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Save into empty output paths")
    args = parser.parse_args()
    data, stats = run()
    for name, blob in (("results.json.gz", gzip.compress(encode(data), mtime=0)),
                       ("summary.json", encode(stats, indent=2))):
        p = ROOT/name
        if args.record:
            with p.open("xb") as f:
                f.write(blob)
        elif json.loads(encode(data if name.endswith(".gz") else stats)) != json.loads(
                gzip.decompress(p.read_bytes()) if name.endswith(".gz") else p.read_bytes()):
            raise ValueError(f"Mismatch in {p}")
    print(encode(stats["gates"], indent=2).decode(), "CPU", process_time())


if __name__ == "__main__":
    main()
