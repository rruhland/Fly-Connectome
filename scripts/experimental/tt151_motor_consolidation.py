"""Learn which newly paid movements deserve immediate reuse from public outcomes of earlier attempts."""

import argparse
from collections import deque
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt124_regulation_season as school
from . import tt143_carry_the_teacher as comparison
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt151_motor_consolidation")
PLAN = ROOT / "protocol.json"
FIT = ROOT / "risk.npz"
MODES = ("boundary", "surprise", "thinned")


def observation(notes):
    """Summarize a real receive using the policy's public optical and search history."""
    if not notes:
        return None
    # Stop at the first inward observation crossing this range. Later attempts and
    # eventual paddle contact cannot improve the historical forecast.
    stop = next((i + 1 for i, n in enumerate(notes) if n["p"][1] <= -0.88), len(notes))
    notes = notes[:stop]
    cue = notes[-1]
    pos = np.array(cue["p"])
    trials = [r["legal_trials"] for r in notes]
    robust = [r.get("robust", 0) for r in notes]
    return np.r_[
        pos / [0.13, 0.16, 0.07],
        np.log1p(max(trials)),
        min(3, max(robust)),
        min(4, sum(n.get("chosen") is not None for n in notes)) * 0.5,
    ]


def experiences(row):
    """Reconstruct the same post-reward windows from the ordinary public referee."""
    notes = row["searches"]
    used = 0
    paid = 0
    opened = False
    warm_launch = True
    for e in row["events"]:
        if e["kind"] != "legal_return":
            continue
        opened = e["side"] == -1
        if opened:
            warm_launch = False
            continue
        if warm_launch:
            continue
        end = used
        while end < len(notes) and notes[end]["tick"] < e["step"]:
            end += 1
        yield observation(notes[used:end]), True
        used = end
        paid += 1
    if paid != row["score"]["learner"]:
        raise ValueError("Reconstructed reward count differs")
    if opened and row["events"][-1]["kind"] == "point":
        yield observation(notes[used:]), False


class Risks:
    def __init__(self, states, missed):
        self.states = list(states)
        self.missed = list(missed)

    def probability(self, key):
        base = (sum(self.missed) + 1) / (len(self.missed) + 2)
        if key is None or len(self.states) < 12:
            return base
        distances = np.linalg.norm(np.asarray(self.states) - key, axis=1)
        ids = np.argsort(distances, kind="stable")[:16]
        weights = np.exp(-0.5 * (distances[ids] / 1.4) ** 2)
        return float(
            (weights @ np.asarray(self.missed)[ids] + 2 * base) / (weights.sum() + 2)
        )

    def add(self, key, paid):
        if key is not None:
            self.states.append(key)
            self.missed.append(int(not paid))


def train():
    games = _read(school.OUT)["rows"]
    if len(games) != 72:
        raise ValueError("Expected complete earlier teacher experience")
    memory = Risks([], [])
    groups = []
    for i, row in enumerate(games):
        current = list(experiences(row))
        if i >= 36:
            base = (sum(memory.missed) + 1) / (len(memory.missed) + 2)
            for key, paid in current:
                groups.append((memory.probability(key), base, int(not paid), i))
        for key, paid in current:
            memory.add(key, paid)
    arr = np.array(groups)
    cutoff = float(np.quantile(arr[arr[:, 2] == 0, 0], 0.75))
    selective = arr[:, 0] >= cutoff
    brier = np.mean((arr[:, :2] - arr[:, 2:3]) ** 2, axis=0)
    accepted = float(selective[arr[:, 2] == 0].mean())
    result = dict(
        teacher=_hash(school.OUT),
        samples=len(arr),
        games=len(set(arr[:, 3])),
        errors=int(arr[:, 2].sum()),
        prequential_brier=brier.tolist(),
        threshold=cutoff,
        paid_acceptance=accepted,
        observed_failure_high=float(arr[selective, 2].mean()),
        observed_failure_low=float(arr[~selective, 2].mean()),
        informative=bool(
            brier[0] < brier[1] and arr[selective, 2].mean() > arr[~selective, 2].mean()
        ),
    )
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(
        FIT,
        states=np.asarray(memory.states),
        missed=np.asarray(memory.missed),
        threshold=cutoff,
        rate=accepted,
        source=_hash(school.OUT),
    )
    _write(ROOT / "calibration.json", result)


def seal():
    evidence = _read(ROOT / "calibration.json")
    live = _read(comparison.PLAN)
    rule = dict(
        practice=live["practice"],
        teacher=_hash(comparison.TRAINED),
        calibration=_hash(FIT),
        calibration_result=evidence,
        gate=evidence["informative"],
        rule="Play the same 48 fresh distinct measured openings and independently randomized broad opponent goals from the trained bank using ordinary joint planning. Boundary control earns every movement but only reads it from the next game. Surprise condition retains a successful movement immediately and durably only if its pre-existing chance of a miss meets the calibrated threshold. Learn receive difficulty from each subsequent actual paid or failed experience. If the surprise arm improves total returns over the normal immediately updated arm, compare its acquisition rule to outcome-blind thinning at the preassigned rate. No policy receives native ball state, future reward, or opponent targets.",
    )
    if PLAN.exists() and _read(PLAN) != rule:
        raise ValueError("Changed experiment")
    _write(PLAN, rule)


class Player(comparison.learner.season.Player):
    def __init__(self, *args, policy, prior_rows, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy
        with np.load(FIT) as f:
            self.risks = Risks(f["states"], f["missed"])
            self.threshold = float(f["threshold"])
            self.rate = float(f["rate"])
        for row in prior_rows:
            for key, paid in experiences(row):
                self.risks.add(key, paid)
        stock_keep = self.priors.keep

        def keep(archive, tag):
            key = observation(self.notes[self.last_note :])
            self.last_note = len(self.notes)
            probability = self.risks.probability(key)
            self.risks.add(key, True)
            self.diag["observed_paid"] += 1
            keep_now = (
                self.policy == "boundary"
                or (self.policy == "surprise" and probability >= self.threshold)
                or (self.policy == "thinned" and self.thin_rng.random() < self.rate)
            )
            if keep_now:
                self.diag["accepted_paid"] += 1
                return stock_keep(archive, tag)
            return 0

        self.priors.keep = keep

    def missed(self, archive):
        self.diag["observed_failure"] += 1
        self.risks.add(observation(self.notes[self.last_note :]), False)

    def begin(self):
        super().begin()
        self.last_note = 0
        self.starting = deque(self.priors.online, maxlen=self.priors.online.maxlen)
        self.thin_rng = np.random.default_rng([151455, self.serial])

    def search(self, *args, **kwargs):
        if self.policy != "boundary":
            return super().search(*args, **kwargs)
        all_earned = self.priors.online
        self.priors.online = self.starting
        try:
            return super().search(*args, **kwargs)
        finally:
            self.priors.online = all_earned


def run(a):
    design = _read(PLAN)
    if design["calibration"] != _hash(FIT) or design["teacher"] != _hash(
        comparison.TRAINED
    ):
        raise ValueError("Changed training ancestry")
    if a.stage != "boundary" and not design["gate"]:
        raise ValueError("Uninformative held error predictor")
    if a.stage == "thinned" and not _read(ROOT / "initial-results.json")["advance"]:
        raise ValueError("The selective policy did not earn a thinning control")
    dest = ROOT / (a.stage + ".json.gz")
    a.resume = dest.exists()
    prior_rows = _read(dest)["rows"] if a.resume else []
    with patch.object(
        comparison.learner.season,
        "Player",
        lambda *v, **kw: Player(*v, policy=a.stage, prior_rows=prior_rows, **kw),
    ):
        comparison.learner.evaluate(a, comparison.TRAINED, PLAN, dest)


def report():
    design = _read(PLAN)
    paths = {
        "immediate": comparison.ROOT / "teacher.json.gz",
        "boundary": ROOT / "boundary.json.gz",
    }
    if design["gate"]:
        paths["surprise"] = ROOT / "surprise.json.gz"
    if (ROOT / "thinned.json.gz").exists():
        paths["thinned"] = ROOT / "thinned.json.gz"
    out = {}
    for k, p in paths.items():
        d = _read(p)
        if d["cards"] != design["practice"] or len(d["rows"]) != len(d["cards"]):
            raise ValueError("Incomplete assigned comparison")
        for i, (c, r) in enumerate(zip(d["cards"], d["rows"], strict=True)):
            validate(c, r)
            if i and r["memory"]["before"] != d["rows"][i - 1]["memory"]["after"]:
                raise ValueError("Motor memory was reset")
        out[k] = d["rows"]
    r = dict(
        groups={k: summarize(design["practice"], v) for k, v in out.items()},
        comparisons={},
    )
    for k, rows in list(out.items())[1:]:
        r["comparisons"][k] = dict(
            delta=paired_delta(
                [
                    b["score"]["learner"] - a["score"]["learner"]
                    for a, b in zip(out["immediate"], rows, strict=True)
                ]
            ),
            common_arrivals=matched_subset(out["immediate"], rows),
            offered=sum(
                z["planner"]["observed_paid"]
                for z in rows
                if "observed_paid" in z["planner"]
            ),
            accepted=sum(z["planner"].get("accepted_paid", 0) for z in rows),
        )
    if "thinned" in out and "surprise" in out:
        blind, selective = out["thinned"], out["surprise"]
        r["selective_vs_thinned"] = dict(
            delta=paired_delta(
                [
                    v["score"]["learner"] - u["score"]["learner"]
                    for u, v in zip(blind, selective, strict=True)
                ]
            ),
            common_arrivals=matched_subset(blind, selective),
            realized_acceptance={
                k: {
                    "retained": r["comparisons"][k]["accepted"],
                    "paid": r["comparisons"][k]["offered"],
                    "fraction": r["comparisons"][k]["accepted"]
                    / max(1, r["comparisons"][k]["offered"]),
                }
                for k in ("thinned", "surprise")
            },
        )
    r["advance"] = (
        "surprise" in out and r["comparisons"]["surprise"]["delta"]["sum"] > 0
    )
    _write(ROOT / ("results.json" if "thinned" in out else "initial-results.json"), r)


def verify_credit():
    from .tt143_matched_rescue import verify

    report = _read(ROOT / "results.json")
    paths = {key: ROOT / (key + ".json.gz") for key in ("thinned", "surprise")}
    verify(
        paths,
        _read(PLAN)["practice"],
        report["selective_vs_thinned"]["common_arrivals"]["outcomes"],
        ROOT,
        "credit",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "seal", *MODES, "report", "verify"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(deck="practice", n=48, mode="live", cap=240)
    a = p.parse_args()
    if a.stage in MODES:
        run(a)
    else:
        {"fit": train, "seal": seal, "report": report, "verify": verify_credit}[
            a.stage
        ]()
