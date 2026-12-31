"""CL2079. Is a fitted physical prior defensible for faster simulations?"""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import time

import numpy as np

from .wrist_clock79 import ROOT, AXES, SCALE, bodies, replay
from .wrist_clock79_fit import recordings, save

ARCHIVE = Path("artifacts/cl1939_directional_response/results.json.gz")
CHECK = "e833c9a6f1ca3e5f7cc38d4dac82c221644f719b95ea1f4c33f48ba379f566c5"


def increments(x):
    return np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))


def masks(t):
    du, dq = increments(t.u), increments(t.q)
    hold = (du == 0).all(1)[:, None]
    turn = np.zeros_like(du, dtype=bool)
    loaded = turn.copy()
    for j in range(3):
        changes = np.flatnonzero(du[:, j])
        for i, k in zip(changes, changes[1:]):
            if du[i, j] * du[k, j] < 0:
                turn[k, j] = True
                loaded[k, j] = np.sign(du[k, j]) * dq[k-1, j] <= -2

    def windows(start):
        result = start.copy()
        for lag in (1, 2):
            result[lag:] |= start[:-lag]
        return result

    return dict(all=np.ones_like(du, dtype=bool), first=np.arange(len(du))[:, None] < 5,
                held=hold, silent=hold & ~t.wrote[:, None], rewritten=hold & t.wrote[:, None],
                turn=turn, loaded=loaded, turns3=windows(turn), loaded3=windows(loaded))


def error_samples(t, prediction):
    m = masks(t)
    e = prediction - t.q
    v = abs(increments(e))
    out = dict(position=abs(e))
    for name, eligible in m.items():
        out[name] = np.where(eligible, v, np.nan)
    return out


def finite_mean(values):
    valid = values[np.isfinite(values)]
    return float(valid.mean()) if len(valid) else None


def aggregate(samples):
    summary = {}
    for name in samples[0]:
        x = np.concatenate([s[name] for s in samples])
        summary[name] = dict(counts=np.isfinite(x).sum(0).tolist(), mae=finite_mean(x),
                             axes=[finite_mean(j) for j in x.T])
    return summary


def compare(scores, keys):
    pairs = {}
    for other in ("lag", "signed", "uncoupled"):
        metrics = {}
        for name in ("position", "first", "held", "turns3"):
            def error(role, omit=-1):
                x = [t[name] for i, t in enumerate(scores[role]) if i != omit]
                return finite_mean(np.concatenate(x))

            gain = error(other) - error("coupled")
            omitted = [error(other, i) - error("coupled", i) for i in range(len(keys))]
            wins = [finite_mean(o[name]) - finite_mean(c[name])
                    for c, o in zip(scores["coupled"], scores[other], strict=True)
                    if finite_mean(c[name]) is not None]
            metrics[name] = dict(improvement=gain / error(other), worst_omit=min(omitted),
                                 omitted_id=keys[int(np.argmin(omitted))],
                                 better=sum(x > 0 for x in wins), worse=sum(x < 0 for x in wins))
        pairs[other] = metrics
    gate = all(pairs[k][m]["improvement"] >= (.10 if m in ("first", "held") else 0.)
               and (m not in ("first", "held") or pairs[k][m]["worst_omit"] > 0)
               for k in ("lag", "signed") for m in ("first", "held", "position", "turns3"))
    return dict(passed=gate, controls=pairs)


def reversals(tapes, predictions, threshold):
    """Successive material changes in rounded readings. Require both signs."""
    def events(t, q):
        delta = increments(np.rint(q))
        found = []
        for i, j in np.argwhere((abs(delta[:-1]) >= threshold) &
                                (abs(delta[1:]) >= threshold) &
                                (delta[1:] * delta[:-1] < 0)):
            found.append([t.key, int(i+1), AXES[j], int(np.sign(delta[i+1, j]))])
        return found

    truth = [e for t in tapes for e in events(t, t.q)]
    out = dict(observed=truth)
    for key, preds in predictions.items():
        found = [e for t, q in zip(tapes, preds, strict=True) for e in events(t, q)]
        out[key] = dict(hits=[e for e in truth if e in found], false=[e for e in found if e not in truth])
    return out


def hold_ranges(t, prediction):
    held = masks(t)["held"][:, 0]
    cuts = np.diff(np.r_[False, held, False].astype(int))
    readings = np.vstack((np.zeros(3), prediction))
    rows = []
    for i, end in zip(np.flatnonzero(cuts == 1), np.flatnonzero(cuts == -1), strict=True):
        q = readings[i:end+1]
        path = abs(np.diff(q, axis=0)).sum(0)
        excess = np.maximum(q.max(0) - np.maximum(q[0], q[-1]),
                            np.minimum(q[0], q[-1]) - q.min(0))
        rows.append(dict(id=t.key, start=int(i), end=int(end), travel=path.tolist(),
                         excursion=excess.tolist()))
    return rows


def turn_lag(t, prediction):
    m = masks(t)
    du = increments(t.u)
    dq = increments(np.rint(prediction))
    records = []
    for i, j in np.argwhere(m["turn"]):
        next_turn = np.flatnonzero(m["turn"][i+1:, j])
        end = int(i+1+next_turn[0]) if len(next_turn) else len(t.q)
        movement = np.flatnonzero(dq[i:end, j] * np.sign(du[i, j]) >= 2)
        delay = float(t.ms[i + movement[0]+1] - t.ms[i]) if len(movement) else None
        records.append(dict(id=t.key, axis=AXES[j], read=int(i), loaded=bool(m["loaded"][i, j]),
                            ms=delay, observed_until_ms=float(t.ms[end]-t.ms[i])))
    return records


def motion(tapes, predictions):
    combined, turns = {}, {}
    for name, series in predictions.items():
        ranges, lag = [], []
        for t, pred in zip(tapes, series, strict=True):
            ranges += hold_ranges(t, pred)
            lag += turn_lag(t, pred)
        axes = {}
        for axis in AXES:
            observed = [e["ms"] for e in lag if e["axis"] == axis and e["ms"] is not None]
            axes[axis] = dict(eligible=sum(e["axis"] == axis for e in lag),
                              resolved=len(observed), median_ms=float(np.median(observed)) if observed else None)
        turns[name] = dict(axes=axes, events=lag)
        combined[name] = dict(ranges=ranges,
                              total_travel=np.sum([e["travel"] for e in ranges], axis=0).tolist(),
                              worst_excursion=np.max([e["excursion"] for e in ranges], axis=0).tolist())
    return dict(holds=combined, delays=turns)


def timing(tapes):
    durations = np.concatenate([t.cost for t in tapes])
    receipts = np.concatenate([t.rows[:, 1] * 1000 for t in tapes])
    return dict(completed=len(durations), percentiles=[50, 95, 99, 100],
                status_through_ack_ms=np.percentile(durations, [50, 95, 99, 100]).tolist(),
                sample_to_ack_ms=np.percentile(receipts, [50, 95, 99, 100]).tolist(),
                longer_than_period={hz: int((durations > 1000/hz).sum()) for hz in [30, 40, 50, 100]})


def validate(models):
    all_tapes = recordings(range(41, 59))
    tapes = all_tapes[10:]
    archive = ARCHIVE.read_bytes()
    if sha256(archive).hexdigest() != CHECK:
        raise ValueError("Wrong comparator")
    baseline = json.loads(gzip.decompress(archive))["desk"]["predictions"]
    predictions = {k: [np.array(p) for p in baseline[k]] for k in ("pool", "signed")}
    predictions.update({k: [replay(models[k], t.rows) for t in tapes]
                        for k in ("lag", "uncoupled", "coupled")})
    for name in ("positive_wait", "coalesce"):
        for t in all_tapes:
            np.testing.assert_array_equal(replay(models[name], t.rows), replay(models["coupled"], t.rows))
    errors = {k: [error_samples(t, p) for t, p in zip(tapes, preds, strict=True)]
              for k, preds in predictions.items()}
    per_attempt = {t.key: {k: aggregate([s[i]]) for k, s in errors.items()} for i, t in enumerate(tapes)}
    radius = np.array(json.loads((ROOT / "bodies.json").read_bytes())["omitted_p90_counts"])
    residuals = np.concatenate([s["position"] for s in errors["coupled"]])
    alternatives = np.stack([np.concatenate([replay(v, t.rows) for t in tapes])
                             for k, v in models.items() if k.startswith("omit_")])
    truth = np.concatenate([t.q for t in tapes])
    inside = (truth >= alternatives.min(0)) & (truth <= alternatives.max(0))
    uncertainty = dict(omitted_p90=radius.tolist(), coverage=(residuals <= radius).mean(0).tolist(),
                       later_p90=np.percentile(residuals, 90, axis=0).tolist(),
                       min_max_coverage=inside.mean(0).tolist(),
                       mean_span=np.ptp(alternatives, axis=0).mean(0).tolist())
    return dict(archive_sha256=CHECK, completed=sum(len(t.cost) for t in all_tapes),
                unresolved_replay=len(all_tapes), timing=timing(tapes), uncertainty=uncertainty,
                gate=compare(errors, [t.key for t in tapes]), by_id=per_attempt,
                summary={k: aggregate(s) for k, s in errors.items()},
                events={k: reversals(tapes, predictions, k) for k in (2, 3)},
                motion=motion(tapes, {"observed": [t.q for t in tapes], **predictions}))


def dense(law, wrist):
    """One ms sampling of a simulated flex reference. No bus or blade."""
    n = len(wrist)
    rows = np.zeros((n, 6))
    rows[0, 0] = 1.
    rows[:, 2] = .001
    rows[:, 5] = wrist
    return np.r_[0., replay(law, rows)[:, 2]]


def first_ms(condition):
    hit = np.flatnonzero(condition)
    return int(hit[0] + 1) if len(hit) else None


def step_probe(law, previous, target, ms):
    # Same +20 change from three initial states. Include both 5 degree steps
    # as separate extrapolations of the held reference.
    request = np.r_[np.full(ms, previous), np.full(500, target)]
    q = dense(law, request)
    signed = np.sign(target - previous)
    stroke = (q[ms+1:] - q[ms]) * signed
    progress = stroke / abs(target - previous)
    speed = np.diff(q[ms:]) * 1000 * SCALE
    return dict(at_write=float(q[ms]), one_ms_prior_deg_s=float((q[ms]-q[ms-1])*1000*SCALE) if ms else 0.,
                first_motion_ms=first_ms(speed * signed > 1.),
                half_ms=first_ms(progress >= .5), t85_ms=first_ms(progress >= .85),
                peak_deg_s=float(np.max(signed * speed)), adverse_counts=float(max(-stroke.min(), 0.)),
                over_target_counts=float(max(0., ((q[ms:] - target) * signed).max())),
                after_100_ms=float(q[ms+100]), final=float(q[-1]))


def rhythm_probe(law, hz):
    # A frequency-response test, not a proposed stroke. Latch at nearest ms.
    frequency = 4.6
    stop = 1000
    t = np.rint(1000 * np.arange(hz) / hz).astype(int)
    values = np.rint(-20 * np.sin(2 * np.pi * frequency * t * .001))
    wrist = np.repeat(values, np.diff(np.r_[t, stop + 500]))
    q = dense(law, wrist)
    v = np.diff(q) * (1000 * SCALE)
    hold = q[stop:]
    at = np.arange(500, stop)
    phase = 2 * np.pi * frequency * .001 * at
    basis = np.stack([-np.sin(phase), np.cos(phase), np.ones_like(phase)], axis=1)
    a, b, _ = np.linalg.lstsq(basis, q[at], rcond=None)[0]
    return dict(amplitude_counts=float(np.hypot(a, b)), lag_ms=float(
        np.arctan2(b, a) * 1000 / (2 * np.pi * frequency)),
        peak_deg_s=float(abs(v[:stop]).max()), retained=float(wrist[-1]),
        travel_500=float(abs(np.diff(hold)).sum()), excursion_500=float(max(
            hold.max() - max(hold[0], hold[-1]), min(hold[0], hold[-1]) - hold.min())),
        end_error=float(hold[-1] - wrist[-1])), q


def challenge(models):
    result, traces = {}, {}
    for name, model in models.items():
        steps = {k: step_probe(model, *probe) for k, probe in {
            "negative": (0., -20., 0), "positive": (0., 20., 0),
            "reversing": (-20., 0., 100), "settled": (-20., 0., 500),
            "negative5": (0., -57., 0), "positive5": (0., 57., 0)}.items()}
        periodic = {}
        for hz in (30, 40, 100):
            periodic[hz], traces[name, hz] = rhythm_probe(model, hz)
        result[name] = dict(steps=steps, periodic=periodic)
    for name, data in result.items():
        for hz, metrics in data["periodic"].items():
            metrics["largest_delta_from_coupled"] = float(
                np.max(abs(traces[name, hz] - traces["coupled", hz])))
    return result


if __name__ == "__main__":
    start = time.process_time()
    models = bodies()
    save(ROOT / "validation.json", validate(models))
    save(ROOT / "probes.json", challenge(models))
    print("Validation and probes CPU seconds", round(time.process_time() - start, 3))
