"""Validate reusable starting memories using real online games while learning rapidly in every rally."""

import argparse
from ast import literal_eval
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt111_continual_retention as parent
from .tt4_transfer_trial import _read, _write, _hash
from .tt54_training_speedups import enabled

ROOT = Path("artifacts/tt116_validate_memory")
PLAN = ROOT / "protocol.json"
BASE = parent.ROOT / "live-36.json.gz"
OLD = parent.prior.CARRY
course, season = parent.course, parent.season
BLOCK = 24
CAPACITY = 768


def npz(path):
    return path.with_suffix("").with_suffix(".npz")


def read_bank(f, prefix=""):
    return list(
        zip(
            f[prefix + "states"],
            f[prefix + "goals"],
            map(literal_eval, f[prefix + "tags"]),
            strict=True,
        )
    )


def arrays(bank, prefix=""):
    return {
        prefix + "states": np.asarray([r[0] for r in bank]),
        prefix + "goals": np.asarray([r[1] for r in bank]),
        prefix + "tags": np.array([repr(r[2]) for r in bank]),
    }


def choose_challenger(scores, choices):
    """Compare log survival in temporally adjacent randomized pairs of games."""
    if len(scores) != BLOCK or len(choices) != BLOCK:
        raise ValueError("Incomplete block")
    values = np.log1p(scores).reshape(-1, 2)
    labels = np.array(choices).reshape(-1, 2)
    if not np.all(labels.sum(1) == 1):
        raise ValueError("Expected one of each memory per pair")
    delta = np.sum(values * (2 * labels - 1), axis=1)
    return int((delta > 0).sum()) >= 7 and delta.mean() >= 0.07


def plan():
    d = _read(parent.PLAN)
    cards = d["practice"][36:132]
    if len(cards) != 96 or len({c["id"] for c in cards}) != 96:
        raise ValueError("Need independent starts")
    rng = np.random.default_rng(1167054)
    choices = np.concatenate(
        [rng.permutation([0, 1]) for _ in range(len(cards) // 2)]
    ).tolist()
    ROOT.mkdir(exist_ok=True)
    design = dict(
        practice=cards,
        choices=choices,
        block=BLOCK,
        previous=_hash(parent.PLAN),
        initial=str(BASE),
        former=str(OLD),
        former_sha=_hash(OLD),
        rule="On the next 96 distinct assigned starts after ordinary point 36, each adjacent pair randomly assigns one full continuously learning match to each of two stored starting memories. Retain all rewarded fragments from both into a common rolling worker. At each 24-point boundary, promote a challenger only if its log(1+returns) exceeds the incumbent on seven of 12 pairs and by 0.07 on average. Then test the current worker against the winner. Compare with the continuously rolling TT111 player on identical opponent streams. Every issued action uses RGB, encoders and the unchanged direct-joint actor. The choice between games uses only past actual scores. A fixed-initializer comparison measures the effect of changes in persistent memory.",
    )
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changed assigned matches")
    _write(PLAN, design)


class Archive:
    def __init__(self, incumbent, challenger):
        self.banks = [list(incumbent), list(challenger)]
        self.worker = deque(incumbent, maxlen=CAPACITY)
        self.scores = []
        self.index = 0

    def finish(self, score, earned, schedule):
        self.worker.extend(earned)
        self.scores.append(score)
        self.index += 1
        promoted = None
        if self.index % BLOCK == 0:
            promoted = bool(
                choose_challenger(
                    self.scores, schedule[self.index - BLOCK : self.index]
                )
            )
            self.banks = [self.banks[int(promoted)], list(self.worker)]
            self.scores = []
        return promoted


def run(a):
    d = _read(PLAN)
    factual = _read(BASE)
    if not (
        len(factual["rows"]) == 36
        and factual["cards"][:36] == _read(parent.PLAN)["practice"][:36]
        and factual["checkpoint_sha256"] == _hash(npz(BASE))
        and d["former_sha"] == _hash(OLD)
    ):
        raise ValueError("Unmatched starting experience")
    with np.load(npz(BASE)) as f, np.load(npz(OLD)) as g:
        archive = Archive(read_bank(f), read_bank(g))
        serial = int(f["serial"])
    schedule = d["choices"]
    oldplay = course.mpc.play
    ordinary_load = course.resume

    def restore(model, path, doc):
        if path == npz(BASE):
            doc = dict(doc, rows=[None] * (serial - 36) + doc["rows"])
        else:
            with np.load(path) as f:
                archive.banks = [read_bank(f, "inc_"), read_bank(f, "new_")]
                archive.worker = deque(read_bank(f), maxlen=CAPACITY)
                archive.index = int(f["game_index"])
                archive.scores = f["block_scores"].tolist()
        return ordinary_load(model, path, doc)

    def save(model, path):
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                **arrays(archive.worker),
                **arrays(archive.banks[0], "inc_"),
                **arrays(archive.banks[1], "new_"),
                serial=model.serial,
                game_index=archive.index,
                block_scores=np.array(archive.scores, dtype=int),
            )
        sha = _hash(tmp)
        tmp.replace(path)
        return sha

    def play(*args, **kwargs):
        model = args[10]
        choice = schedule[archive.index] if a.policy == "adaptive" else 0
        memory = model.priors.online
        memory.clear()
        memory.extend(archive.banks[choice])
        row = oldplay(*args, **kwargs)
        start = row["memory"]["before"]
        earned = [r for r in memory if r[2][:2] == ("live", model.serial)]
        if len(earned) != row["planner"].get("credited_fragments", 0):
            raise ValueError("Lost a newly rewarded fragment")
        fast = row["memory"]["after"]
        if a.policy == "adaptive":
            promoted = archive.finish(row["score"]["learner"], earned, schedule)
        else:
            archive.index += 1
            promoted = None
        memory.clear()
        memory.extend(archive.worker)
        row["memory"]["after"] = model.priors.digest()
        row["validation"] = dict(
            selected=choice,
            start=start,
            fast_end=fast,
            new_earned=len(earned),
            promoted=promoted,
        )
        return row

    rank = season.fresh.shot.Coverage(_read(season.fresh.RISK))
    with (
        enabled(),
        patch.object(course, "PLAN", PLAN),
        patch.object(course, "resume", restore),
        patch.object(course, "save", save),
        patch.object(course.mpc, "play", play),
        patch.object(
            course.mpc, "MPC", lambda *v, **kw: season.Player(*v, coverage=rank, **kw)
        ),
    ):
        course.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=("plan", "adaptive", "fixed"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(mode="live", deck="practice", carry=BASE, cap=240)
    a = p.parse_args()
    a.n = 96 if a.policy == "adaptive" else 24
    a.out = ROOT / (a.policy + ".json.gz")
    plan() if a.policy == "plan" else run(a)
