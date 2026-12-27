"""CL1661. Matched-command shoulder replays with and without measurement resets."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import hold_forecast, relaxing_shoulder as model, response_shape
from .peer_motion_score import SHAPE, STEP, digest

ROOT = Path("artifacts/cl1661_relaxing_shoulder")
LOCK = "f73f99a2581b9b8512f155312469d98f062e080fb9cd110a190d5daa088d23bf"


def quantize(position, bias=0.):
    return np.floor(np.asarray(position) + bias + .5).astype(int)


def labels(v, threshold=2):
    """Sign of abrupt departure indexed by center read, zero outside an event."""
    v = np.asarray(v)
    material = (abs(v[1:]) >= threshold) & (abs(v[:-1]) >= threshold)
    return np.r_[0, np.where(material & (v[1:]*v[:-1] < 0), np.sign(v[1:]), 0)]


def assess(key, u, q, forecast, *, bias=0., reset=False):
    actual = np.diff(q)
    positions = quantize(forecast, bias)
    predicted = positions[1:] - (q[:-1] if reset else positions[:-1])
    turns = labels(actual)
    if reset:
        proposed = np.zeros(len(turns), int)
        proposed[1:] = np.where((abs(actual[:-1]) >= 2) & (abs(predicted[1:]) >= 2)
                                & (actual[:-1]*predicted[1:] < 0), np.sign(predicted[1:]), 0)
    else:
        proposed = labels(predicted)
    held = np.r_[False, (u[1:-1] == u[:-2]).all(axis=1)]
    changed = np.flatnonzero((u[1:] != u[:-1]).any(axis=1))+1
    start = int(changed[-1]) if changed.size else 0
    events = []
    for i in np.flatnonzero((turns != 0) | (proposed != 0)):
        def legs(v):
            return [[v[i-k:i].sum(), v[i:i+k].sum()] if i >= k and i+k <= len(v) else None
                    for k in (1, 2)]
        events.append(dict(id=key, read=i, held=held[i], actual=turns[i], called=proposed[i],
                           observed=legs(actual), estimated=legs(predicted) if not reset else None,
                           next=predicted[i], nearby=bool(turns[i] and turns[i] in proposed[i-1:i+2])))
    return dict(id=key, held=held, error=abs(predicted-actual),
                position=abs(positions[1:]-q[1:]), events=events, final_read=start,
                tail=[abs(actual[start:]).sum(), abs(predicted[start:]).sum()] if not reset else None)


def summarize(rows):
    events = [e for r in rows for e in r["events"]]
    hits = [e for e in events if e["called"] == e["actual"]]
    extras = [e for e in events if e["called"] and e["called"] != e["actual"]]
    err = np.concatenate([r["error"] for r in rows])
    held = np.concatenate([r["held"] for r in rows])
    tails = np.array([r["tail"] for r in rows if r["tail"] is not None])
    return dict(n=len(err), held=held.sum(), position=np.concatenate([r["position"] for r in rows]).mean(),
                mae=err.mean(), held_mae=err[held].mean() if held.any() else None,
                first=rows[0]["error"].mean(),
                early=np.concatenate([r["error"][:5] for r in rows]).mean(),
                hits=len(hits), extras=len(extras), held_hits=sum(e["held"] for e in hits),
                held_extras=sum(e["held"] for e in extras), near=sum(e["nearby"] for e in events),
                tail=tails.sum(axis=0) if len(tails) else None)


def evaluate(test, parameters, nominal):
    forecasts = {}
    for key, u, q in test:
        targets = u[:, :1].astype(float)
        original = response_shape.predict(response_shape.basis(u), nominal)[:, 0]
        y = model.simulate(targets, parameters)[:, :, 0]
        reset = model.simulate(targets, parameters, measured=q[:, None])[:, :, 0]
        forecasts[key] = dict(roll=np.column_stack([original, y]), observed=reset, q=q, u=u)
    return forecasts


def summaries(forecasts, names):
    results = {}
    for mode, labels_ in (("roll", ["original", *names]), ("observed", names)):
        results[mode] = {}
        for j, name in enumerate(labels_):
            sub = {}
            for bias in (0., -.49, .49):
                rows = [assess(k, v["u"], v["q"], v[mode][:, j], bias=bias,
                               reset=mode == "observed") for k, v in forecasts.items()]
                entry = dict(stats=summarize(rows))
                if not bias:
                    entry["rows"] = rows
                sub[str(bias)] = entry
            results[mode][name] = sub
    return results


def main():
    start = process_time()
    dst = ROOT/"results.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    assert digest(ROOT/"PROTOCOL.md") == LOCK
    raw = hold_forecast.recorded()
    source = json.loads(SHAPE.read_bytes())
    checksum = sha256(raw.encode()).hexdigest()
    assert checksum == source["digest"]
    samples = [(key, quantize(np.array([x[1] for x in tape])/STEP),
                quantize(np.array([x[2][0] for x in tape])/STEP))
               for key, tape in hold_forecast.read(StringIO(raw))]
    assert [k for k, *_ in samples] == [str(i) for i in range(41, 59)]
    training = [(u[:, 0], q) for _, u, q in samples[:10]]
    fit = {k: model.fit(training, k) for k in ("full", "no_spring", "no_friction")}
    for i, (key, *_rest) in enumerate(samples[:10]):
        fit["without_"+key] = model.fit(training[:i]+training[i+1:])
    forecasts = evaluate(samples[10:], np.stack([p for p, _ in fit.values()]),
                         np.asarray(source["fits"]["original"]))
    results = summaries(forecasts, list(fit))
    paths = [Path(__file__), Path(model.__file__), ROOT/"PROTOCOL.md", SHAPE,
             *(Path(__file__).with_name(f"{s}.py") for s in
               ("hold_forecast", "response_shape", "peer_motion_score", "peer_motion",
                "opening_replay", "cross_axis", "arm_profile", "servo_distribution"))]
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}
    pins[hold_forecast.SOURCE] = checksum
    payload = dict(pins=pins, names=model.NAMES, fits=fit, forecasts=forecasts,
                   results=results, cpu=process_time()-start)
    with dst.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, default=lambda x: x.tolist(),
                                         allow_nan=False).encode(), mtime=0))
    print(payload["cpu"])
    for k in ("original", "full", "no_spring", "no_friction"):
        print(k, results["roll"][k]["0.0"]["stats"])


if __name__ == "__main__":
    main()
