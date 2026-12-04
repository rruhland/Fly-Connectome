"""Resolve TT487's present residual by aligning short causal observation prefixes."""
from argparse import ArgumentParser
from collections import deque
from functools import lru_cache
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt487_teacher_residual as base
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json


ROOT = Path("artifacts/tt496_observed_sequence")
PLAN = ROOT / "protocol.json"
SOURCE_CONTROL = 10151
FOLDS = ((0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11))
LAGS = (2, 4, 7)
# Disjoint ordered offsets allow up to two observed clocks of local stretch.
RANGES = ((2, 3), (4, 5, 6), (7, 8, 9))
MAX_LAG = 9
PATH_COLUMNS = np.r_[0:6, 7:12]
NEAR = 60
POOL = 120


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        plan = _read(PLAN)
        if any(_hash(Path(f)) != h for f, h in plan["pins"].items()):
            raise ValueError("Sequence, source, or opponent changed")
        return plan
    p = base.seal()
    a = base.source.direct.lesson.prior.seal(
        ROOT / "allocation.json", Path(__file__), 4961204, 9, 1000
    )
    cards = [c for w in ("compact", "lateral")
             for c in [r for r in a["assessment"] if r["exposure"] == w][:4]]
    if len(cards) != 8 or len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Require eight distinct independently assigned releases")
    pins = [Path(__file__), ROOT / "allocation.json", base.PLAN,
            base.ROOT / "residual.npz", base.ROOT / "training.json",
            base.ROOT / f"held-{SOURCE_CONTROL}-residual.json.gz",
            Path(base.local.partner.__file__), *[Path(f) for f in p["demos"]]]
    plan = dict(pins={str(f): _hash(f) for f in pins},
                held=cards, shots={str(c["id"]): a["shots"][str(c["id"])] for c in cards},
                folds=FOLDS, history_lags=LAGS, matched_lags=RANGES,
                source_control=SOURCE_CONTROL,
                method="Same raw field, TT476 keys and current target residual as TT487. Short "
                "causal changes in stereo and observed encoder angles discriminate similar current "
                "cues among 120 neighbors. The original 60-neighbor local affine fit acts on "
                "current states with the sequence-adjusted distances. Candidate history ends at "
                "its current key, not an upcoming command or index. Held outcomes are eight new "
                "paired complete independent TT478 points, not continuous win-carry streaks.")
    _write(PLAN, plan)
    return plan


class History:
    """Training-side previous observations only. No lookup past a candidate row."""

    def __init__(self, keys, targets, counts):
        if len(keys) != sum(counts):
            raise ValueError("History ends do not align with the TT487 key bank")
        self.tree = cKDTree(keys)
        self.keys = keys
        self.targets = targets
        self.opt = keys[:, PATH_COLUMNS]
        self.age = keys[:, 6]
        self.starts = np.repeat(np.cumsum([0, *counts[:-1]]), counts)

    def ranked(self, key, history):
        dist, near = self.tree.query(key, k=POOL, eps=.05)
        if dist[0] < 1e-5:
            return dist[:NEAR], near[:NEAR], False
        delta = np.zeros_like(dist)
        now = key[PATH_COLUMNS]
        for lag, options in zip(LAGS, RANGES):
            running = np.full(len(near), np.inf)
            before = history[-1-lag]
            qdisp = now - before[PATH_COLUMNS]
            for past in options:
                prev = np.maximum(near - past, self.starts[near])
                move = self.opt[near] - self.opt[prev]
                err = np.sum((move - qdisp) ** 2, axis=1)
                valid = (near - past >= self.starts[near]) & (self.age[prev] < 5.)
                running = np.minimum(running, np.where(valid, err, np.inf))
            delta += running / len(LAGS)
        score = dist**2 + delta
        order = np.argsort(score, kind="stable")[:NEAR]
        if not np.isfinite(score[order]).all():
            return dist[:NEAR], near[:NEAR], False
        return np.sqrt(score[order]), near[order], True


@lru_cache(maxsize=1)
def histories():
    _, keys, targets = base.bank()
    train = _read(base.ROOT / "training.json")["rows"]
    return History(keys, targets, [r["clocks"] for r in train])


class Player(base.Player):
    def __init__(self, role):
        super().__init__("raw")
        self.correct = True
        self.bank = histories()
        self.ring = deque(maxlen=MAX_LAG + 1)
        self.used = 0

    def value(self, key, history):
        bank = self.bank
        if (len(history) > MAX_LAG and key[6] < 5.
                and all(history[-1-k][6] < 5. for k in LAGS)):
            dist, near, used = bank.ranked(key, history)
        else:
            dist, near = bank.tree.query(key, k=NEAR, eps=.05)
            used = False
        self.used += used
        delta = bank.targets[near]
        if not np.any(delta):
            return np.zeros(5)
        if dist[0] < 1e-5:
            return delta[0]
        # TT487's unchanged current-key local affine fit. Only its neighbors and
        # weights change. No teacher trajectory is queued, advanced, or tracked.
        offset = bank.keys[near] - key
        weight = 1. / np.maximum(dist, .05) ** 2
        weight /= weight.sum()
        center = weight @ offset
        mean = weight @ delta
        z = offset - center
        gram = z.T @ (weight[:, None] * z)
        gram.flat[::len(gram)+1] += .035
        tangent = np.linalg.solve(gram, z.T @ (weight[:, None] * (delta - mean)))
        return np.clip(mean - center @ tangent, delta.min(0), delta.max(0))

    def adjustment(self, key):
        self.ring.append(key)
        return self.value(key, self.ring)


def grade(core):
    """In a separate process from play. Native geometry supplies rails only."""
    plan = seal()
    base.source.motor.worker([core])
    _, _, stride, lo, hi = base.source.motor.WORLD[0][1]
    stride, lo, hi = (v[:5] for v in (stride, lo, hi))
    source = histories()
    counts = [r["clocks"] for r in _read(base.ROOT / "training.json")["rows"]]
    ranges = np.cumsum([0, *counts])
    groups = np.repeat(np.arange(len(counts)), counts)
    report = []
    for held in FOLDS:
        train = ~np.isin(groups, held)
        raw = base.Player("raw")
        seq = Player("sequence")
        seq.bank = History(source.keys[train], source.targets[train],
                           [c for i, c in enumerate(counts) if i not in held])
        raw.tree, raw.keys, raw.targets = seq.bank.tree, seq.bank.keys, seq.bank.targets
        for i in held:
            start, end = ranges[i:i+2]
            release = source.keys[start:end]
            archive = _read(Path(base.seal()["demos"][i]))["record"]
            observations = archive["public_demonstration"]
            ref = np.array([r["ref"][:5] for r in observations])
            raw_goal = np.array([r["base_ref"][:5] for r in observations])
            issued = np.array([r["u"][:5] for r in observations])
            active = abs(source.targets[start:end]).max(1) > .015
            contact = np.zeros(end - start, bool)
            for leg in archive["placements"]["delivered"]:
                if leg["near_contact"] is not None and leg["near_landed"]:
                    t = leg["near_contact"]["step"] - 1
                    contact[max(0, t-7):t+1] = True
            detail = dict(release=i)
            for name, mask in (("paid_last_8", contact), ("active", active), ("passive", ~active)):
                ids = np.flatnonzero(mask)
                ids = ids[np.linspace(0, len(ids)-1, min(384, len(ids)), dtype=int)]
                if not len(ids):
                    continue
                used = seq.used
                selected = [release[j] for j in ids]
                out0 = np.array([raw.adjustment(k) for k in selected])
                out1 = np.array([seq.value(k, release[max(0, j-MAX_LAG):j+1])
                                 for j, k in zip(ids, selected)])
                def command(output):
                    return np.clip((np.clip(raw_goal[ids] + output, lo, hi) - ref[ids]) / stride, -.8, .8)
                a, b = command(out0), command(out1)
                actual = issued[ids]
                efforts = abs(actual) > .13
                detail[name] = dict(clocks=len(ids), history=seq.used-used,
                                    changed=int((np.max(abs(a-b), axis=1) > .01).sum()),
                                    strong_axes=int(efforts.sum()))
                for mode, value in (("original", a), ("sequence", b)):
                    detail[name][mode] = dict(rms=float(np.mean((value - actual)**2)**.5),
                                              wrong=int(np.sum((value*actual < -.013) & efforts)))
            report.append(detail)
            print("grade", i, [(p,d["original"]["rms"],d["sequence"]["rms"])
                              for p,d in detail.items() if p!="release"], flush=True)
    rms = {}
    for section in ("paid_last_8", "active", "passive"):
        stage = [r[section] for r in report if section in r]
        rms[section] = {}
        for mode in ("original", "sequence"):
            rms[section][mode] = dict(
                rms=float(np.mean([r[mode]["rms"] for r in stage])),
                wrong_fraction=sum(r[mode]["wrong"] for r in stage) / sum(r["strong_axes"] for r in stage))
    _write(ROOT / "teacher-diagnostic.json", dict(plan=_hash(PLAN), releases=report, scores=rms))
    print(rms, flush=True)


def point(card, shot, role, actor):
    readers = []
    def wrapper(name):
        pupil = actor(name)
        readers.append(pupil)
        return pupil
    with patch.object(base.source, "far", base.local.partner), patch.object(base.local.court.actor, "Player", wrapper):
        r = base.local.court.native(card, shot, role)
    record = r["record"]
    q0 = np.asarray(record["public_demonstration"][0]["q"])
    ready = np.asarray(_read(base.source.PLAN)["ready"])
    if not np.array_equal(q0, ready):
        raise ValueError(f"Native launch starts from a different encoder posture: {q0}")
    return dict(plan=_hash(PLAN), card=card, role=role, summary=r["summary"],
                events=record["events"], placements=record["placements"],
                commands=record["actions"], history_clocks=getattr(readers[0], "used", 0))


def sentinel(stage):
    p = base.seal()
    control = str(SOURCE_CONTROL)
    c = next(c for c in p["held"] if str(c["id"]) == control)
    old = _read(base.ROOT / f"held-{control}-residual.json.gz")
    new = point(c, p["shots"][control], "residual", base.Player)
    parity = {k:digest_json(old[k]) == digest_json(new[k]) for k in
              ("commands", "events", "placements")}
    if not all(parity.values()) or new["summary"]["legal"] != old["summary"]["legal"]:
        raise RuntimeError(f"Reference TT487 did not reproduce: {parity}")
    _write(ROOT / f"sentinel-{stage}.json", dict(id=c["id"], parity=parity, legal=new["summary"]["legal"]))


def play(core):
    from .tt483_score import tally
    p = seal()
    base.source.motor.worker([core])
    sentinel("before")
    for c in p["held"]:
        uid = c["id"]
        for mode, actor in (("residual", base.Player), ("sequence", Player)):
            path = ROOT / f"held-{uid}-{mode}.json.gz"
            if path.exists():
                if _read(path)["plan"]!=_hash(PLAN):
                    raise ValueError("Different archived course")
                continue
            r = point(c, p["shots"][str(uid)], mode, actor)
            _write(path, r)
            print("complete", uid, mode, r["summary"]["legal"], r["history_clocks"], flush=True)
    sentinel("after")
    _write(ROOT / "transfer.json", tally(ROOT, p["held"], ("residual", "sequence"), "held"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "grade", "play"))
    parser.add_argument("--core", type=int, default=2)
    args = parser.parse_args()
    if args.mode == "seal":
        seal()
    else:
        globals()[args.mode](args.core)
