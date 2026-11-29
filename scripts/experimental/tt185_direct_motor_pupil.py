"""Distill causal direct servo commands from the arm's own physically scored play."""

import argparse
from pathlib import Path

import numpy as np

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt185_direct_motor_pupil")
PLAN = ROOT / "protocol.json"
SRC = Path("artifacts/tt75/forward-only")
SOURCES = tuple(SRC / f"fresh-{k}.json.gz" for k in ("stock", "dense"))
UNITS = 192
SHORT = 4


def seal():
    ids = []
    for f in SOURCES:
        d = _read(f)
        current = [r["shot"]["id"] for r in d["rows"]]
        if len(set(current)) != 32 or len(current) != 32 or (ids and current != ids):
            raise ValueError("Expected complete matched ordinary and dense archives")
        ids = current
    plan = dict(
        hashes={str(p): _hash(p) for p in SOURCES},
        train=ids[:24],
        held=ids[24:],
        design="Cross-body control research starts by testing direct closed-loop imitation of previously issued physical joint commands on the original body. A fixed nonlinear recurrent reservoir and regularized linear output use only recent standard public stereo estimates, own encoders, past command references and issued rates. Each source label is an actually issued rate command. Nearby actions at the same time are never future inputs. Train a success-conditioned readout and a dose-blind all-attempt readout, and compare against linear causal features and simple persistence. No hand-authored motion family, privileged state, extra native trajectories or backpropagation. Validate on all eight disjoint releases and both independent controllers' achieved motions, scoring incoming terminal work, not home idling. Four-tick integrated displacement is evaluated starting from the same source state, using the held teacher's causal body observations (each step is teacher-forced). This is a motion imitation screen only. To advance, a nonlinear pupil must reduce held paid four-tick path error by at least 15% versus holding the last signed command, reduce error versus affine imitation, and beat persistence on six of eight releases. Next physical comparisons must issue closed-loop rates on real original-arm balls, first with matched ordinary/paid controls; movement prediction alone is never a scored return.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed assignments")
    _write(PLAN, plan)


def features(x, q, ref, delta, previous):
    valid = x is not None
    optical = (
        (np.asarray(x) - np.array([0, 0, 1.10, 0, 0, 0])) / [0.32, 1.8, 0.50, 2, 5, 3]
        if valid
        else np.zeros(6)
    )
    return np.r_[
        float(valid),
        np.clip(optical, -3, 3),
        q / 2,
        np.clip((ref - q) / 0.34, -3, 3),
        np.clip(delta / 0.065, -3, 3),
        previous,
    ]


class History:
    def __init__(self):
        rng = np.random.default_rng(185291126)
        self.inputs = rng.normal(size=(UNITS, 27)) / np.sqrt(10)
        self.memory = rng.normal(size=(UNITS, UNITS)) / np.sqrt(UNITS) * 0.76
        self.bias = rng.uniform(-1, 1, UNITS)
        self.reset()

    def reset(self):
        self.state = np.zeros(UNITS)

    def read(self, f):
        self.state = 0.35 * self.state + 0.65 * np.tanh(
            self.inputs @ f + self.memory @ self.state + self.bias
        )
        return np.r_[1.0, f, self.state]


def collect(plan):
    history = History()
    groups = []
    for file in SOURCES:
        if _hash(file) != plan["hashes"][str(file)]:
            raise ValueError("Source changed")
        for row in _read(file)["rows"]:
            history.reset()
            actions = np.asarray(row["actions"])[:, :5]
            notes = row["forward_observer"]["decisions"]
            if len(notes) != len(actions):
                raise ValueError("Incomplete observation clocks")
            prior_q = np.asarray(notes[0]["encoders"][:5])
            old = np.zeros(5)
            data = []
            enabled = []
            for tick, (note, action) in enumerate(zip(notes, actions, strict=True)):
                if note["tick"] != tick:
                    raise ValueError("Physical action/optical clock mismatch")
                q = np.asarray(note["encoders"][:5])
                ref = np.asarray(note["reference"][:5])
                x = note["prior"]
                data.append(history.read(features(x, q, ref, q - prior_q, old)))
                enabled.append(
                    x is not None
                    and x[4] < -0.9
                    and -1.62 < x[1] < -0.49
                    and x[2] > 0.77
                )
                old = action
                prior_q = q
            data = np.asarray(data)
            # Referee times segment historical training outcomes only.
            for offer in row["placements"]["delivered"]:
                if not offer.get("near_bounce") or not offer.get("far_contact"):
                    continue
                start = offer["far_contact"]["step"]
                stop = (
                    offer["near_contact"]["step"]
                    if offer.get("near_contact")
                    else len(actions)
                )
                inds = np.flatnonzero(enabled[start:stop]) + start
                if not len(inds):
                    continue
                groups.append(
                    (
                        row["shot"]["id"],
                        bool(offer.get("near_landed")),
                        data[inds],
                        actions[inds],
                        np.asarray(inds),
                        actions[inds - 1],
                    )
                )
    return groups


def error(group, prediction):
    _, _, _, actual, ticks, _ = group
    # Clocks with missing optical readings split the evaluated segments.
    starts = (
        np.where(ticks[SHORT - 1 :] - ticks[: len(ticks) - SHORT + 1] == SHORT - 1)[0]
        if len(ticks) >= SHORT
        else []
    )
    if not len(starts):
        return None
    diffs = prediction - actual
    # Mean Euclidean error of the change in signed-rate units over four controls.
    return float(
        np.sqrt(np.mean([np.mean(diffs[i : i + SHORT], axis=0) ** 2 for i in starts]))
    )


def fit():
    plan = _read(PLAN)
    groups = collect(plan)
    train = [g for g in groups if g[0] in plan["train"]]
    held = [g for g in groups if g[0] in plan["held"]]
    weights = {}
    for method in ("linear", "all", "paid"):
        g = [v for v in train if method != "paid" or v[1]]
        states = np.concatenate([v[2] for v in g])
        if method == "linear":
            states = states[:, :28]
        labels = np.concatenate([v[3] for v in g])
        weights[method] = np.linalg.solve(
            states.T @ states + 0.02 * len(states) * np.eye(states.shape[1]),
            states.T @ labels,
        )
    # Serialize a deterministic fit, with the recurrent transform pinned by its seed.
    np.savez_compressed(ROOT / "motor.npz", **weights)
    summary = {}
    outcomes = {}
    for paid in (False, True):
        by_release = {}
        per_offer = []
        for g in (h for h in held if h[1] == paid):
            predictions = {"previous": g[5]}
            for mode, w in weights.items():
                predictions[mode] = np.clip(g[2][:, : w.shape[0]] @ w, -1, 1)
            values = {k: error(g, v) for k, v in predictions.items()}
            if values["previous"] is None:
                continue
            by_release.setdefault(g[0], []).append(values)
            per_offer.append(values)
        summary[str(paid)] = dict(
            offers=len(per_offer),
            mean={k: float(np.mean([o[k] for o in per_offer])) for k in predictions},
            release_means={
                r: {k: float(np.mean([v[k] for v in d])) for k in predictions}
                for r, d in by_release.items()
            },
        )
    tested = summary["True"]
    for k in ("all", "paid"):
        win = sum(d[k] < d["previous"] for d in tested["release_means"].values())
        m = tested["mean"]
        outcomes[k] = dict(
            releases_beating_persistence=win,
            advance=bool(
                win >= 6 and m[k] < 0.85 * m["previous"] and m[k] < m["linear"]
            ),
        )
    _write(
        ROOT / "screen.json",
        dict(
            train_offers=len(train),
            train_paid=sum(g[1] for g in train),
            train_rows=sum(len(g[2]) for g in train),
            held=summary,
            qualification=outcomes,
            readout_sha256=_hash(ROOT / "motor.npz"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "fit"))
    a = p.parse_args()
    (seal if a.stage == "seal" else fit)()
