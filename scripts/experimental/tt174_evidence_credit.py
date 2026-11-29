"""Spend a fixed online storage budget on successes near actual previous mistakes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt168_sustained_adaptation as campaign
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize, validate
from .tt120_native_continuation import ContinuePlayer

m = campaign.memory
ROOT = Path("artifacts/tt174_evidence_credit")
PLAN = ROOT / "protocol.json"
START = campaign.ROOT / "live-24.json.gz"


def initial():
    with np.load(m.FIT) as f:
        return m.Risks(f["states"], f["missed"]), float(f["threshold"])


def lesson():
    return _read(campaign.stream.ROOT / "assessment.json.gz")["rows"][:1]


def support(model, key):
    """Keep the old probability and separate actual local failure evidence from smoothing."""
    prevalence = (sum(model.missed) + 1) / (len(model.missed) + 2)
    if key is None or not len(model.states):
        return prevalence, prevalence, 0.0
    d = np.linalg.norm(np.asarray(model.states) - key, axis=1)
    ids = np.argsort(d, kind="stable")[:16]
    w = np.exp(-0.5 * (d[ids] / 1.4) ** 2)
    den = w.sum() + 2
    floor = 2 * prevalence / den
    mass = float(w @ np.asarray(model.missed)[ids])
    return float(floor + mass / den), float(floor), mass


def seal():
    stats = {}
    for k, p, initial_rows in [
        ("earlier", m.ROOT / "surprise-24.json.gz", []),
        ("campaign", START, lesson()),
    ]:
        model, threshold = initial()
        for r in initial_rows:
            for key, paid in m.experiences(r):
                model.add(key, paid)
        obs = []
        for r in _read(p)["rows"]:
            actual = 0
            for key, paid in m.experiences(r):
                score, floor, local = support(model, key)
                if not np.isclose(
                    score, model.probability(key), rtol=1e-12, atol=1e-14
                ):
                    raise ValueError("Decomposition changed the score")
                obs.append((paid, score >= threshold, floor >= threshold, local > 0))
                actual += int(paid and score >= threshold)
                model.add(key, paid)
            if actual != r["planner"].get("accepted_paid", 0):
                raise ValueError("Incorrect historical acceptance")
        paid = np.asarray([v for v in obs if v[0]], dtype=bool)
        stats[k] = dict(
            paid=len(paid),
            accepted=int(paid[:, 1].sum()),
            accepted_even_if_no_local_misses=int(paid[:, 2].sum()),
            any_local_miss=int(paid[:, 3].sum()),
        )
    v = stats["campaign"]
    if v["accepted_even_if_no_local_misses"] < 0.75 * v["paid"]:
        raise ValueError("No large prior-only acceptance problem")
    train = _read(campaign.PLAN)["practice"]
    doc = _read(START)
    if len(doc["rows"]) != 24 or train[:24] != doc["cards"][:24]:
        raise ValueError("Wrong motor snapshot")
    future = train[24:48]
    if {r["id"] for r in future} & {r["id"] for r in train[:24]}:
        raise ValueError("Repeated first-season release")
    packet = dict(
        practice=future,
        start=_hash(START),
        weights=_hash(START.with_suffix("").with_suffix(".npz")),
        fit=_hash(m.FIT),
        campaign=_hash(campaign.PLAN),
        observed=stats,
        rule="Keep the earned post-24 bank and earlier public risk experience. In the next 24 complete separately assigned first-season games allow precisely one group to be retained per four successive successful receives across game boundaries (a final incomplete block may retain zero or one). In the evidence arm, retain the first success in a block with effective local evidence of an actual prior miss at or above one half of a nearest neighbor's full unit weight, divided by the smoothed neighborhood size. In the absence of such a success retain the fourth. In the blind control choose one slot per block uniformly in advance, independently of observations and outcome. All scored and failed opportunities continue to train the risk estimator. Compare to the unchanged original active campaign on the identical 24 draws. The initial surplus was diagnosed only on the preceding 24 games and other historical traces; the next 24 were already assigned and the parent course was in progress when this decision was taken. No future parent score selects an offer or enters the new actors. Count every loss. No soft or synthetic reward.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed evidence-credit protocol")
    _write(PLAN, packet)


class Budget:
    def __init__(self, mode):
        self.mode = mode
        self.seen = 0
        self.closed = False

    def take(self, mass):
        block, pos = divmod(self.seen, 4)
        self.seen += 1
        if pos == 0:
            self.closed = False
        chosen = (
            pos == int(np.random.default_rng([1741109, block]).integers(4))
            if self.mode == "blind"
            else (mass >= 0.5 or pos == 3)
        )
        if self.closed or not chosen:
            return False
        self.closed = True
        return True


class Player(ContinuePlayer):
    def __init__(self, *args, mode, earlier, continued, **kwargs):
        super().__init__(*args, **kwargs)
        self.risks, _ = initial()
        self.credit_budget = Budget(mode)
        for r in earlier:
            for key, paid in m.experiences(r):
                self.risks.add(key, paid)
        for r in continued:
            kept = 0
            for key, paid in m.experiences(r):
                if paid:
                    kept += self.credit_budget.take(support(self.risks, key)[2])
                self.risks.add(key, paid)
            if kept != r["planner"].get("accepted_paid", 0):
                raise ValueError("Credit state reconstructed differently")
        ordinary = self.priors.keep

        def earn(archive, tag):
            key = m.observation(self.notes[self.last_note :])
            self.last_note = len(self.notes)
            evidence = support(self.risks, key)[2]
            keep = self.credit_budget.take(evidence)
            self.risks.add(key, True)
            self.diag["observed_paid"] += 1
            if keep:
                self.diag["accepted_paid"] += 1
                self.diag["supported_acceptance"] += int(evidence >= 0.5)
                return ordinary(archive, tag)
            return 0

        self.priors.keep = earn

    def begin(self):
        self.last_note = 0
        super().begin()

    def missed(self, archive):
        self.risks.add(m.observation(self.notes[self.last_note :]), False)


def run(a):
    design = _read(PLAN)
    if _hash(START) != design["start"]:
        raise ValueError("Wrong aged motor bank")
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    continued = _read(out)["rows"] if a.resume else []
    earlier = lesson() + _read(START)["rows"]
    # The snapshot lists the whole parental 96-card schedule but only its first 24 were played.
    with patch.object(
        campaign.stream.learner.season,
        "Player",
        lambda *v, **kw: Player(
            *v, mode=a.stage, earlier=earlier, continued=continued, **kw
        ),
    ):
        campaign.stream.learner.evaluate(a, START, PLAN, out)


def report():
    cards = _read(PLAN)["practice"]
    parent = _read(campaign.OUT)
    if parent["cards"][24:48] != cards or len(parent["rows"]) < 48:
        raise ValueError("Unfinished parent control")
    rows = {"original": parent["rows"][24:48]}
    for k in ("evidence", "blind"):
        d = _read(ROOT / (k + ".json.gz"))
        if d["cards"] != cards or len(d["rows"]) != 24:
            raise ValueError("Incomplete matched comparison")
        rows[k] = d["rows"]
    out = {}
    for k, rs in rows.items():
        for i, (c, r) in enumerate(zip(cards, rs, strict=True)):
            validate(c, r)
            if r["memory"]["before"] != (
                rs[i - 1]["memory"]["after"]
                if i
                else rows["original"][0]["memory"]["before"]
            ):
                raise ValueError("Memory ancestry mismatch")
        accepted = sum(r["planner"].get("accepted_paid", 0) for r in rs)
        s = summarize(cards, rs)
        if k != "original" and not s["own"] // 4 <= accepted <= (s["own"] + 3) // 4:
            raise ValueError("Physical write budget did not hold")
        out[k] = dict(
            s,
            accepted=accepted,
            supported=sum(r["planner"].get("supported_acceptance", 0) for r in rs),
        )
    _write(
        ROOT / "results.json",
        dict(
            groups=out,
            vs_original=campaign.compare(cards, rows["original"], rows["evidence"]),
            vs_blind=campaign.compare(cards, rows["blind"], rows["evidence"]),
        ),
    )


def verify_repair():
    from .tt143_matched_rescue import verify

    paths = {key: ROOT / (key + ".json.gz") for key in ("blind", "evidence")}
    counts = _read(ROOT / "results.json")["vs_blind"]["shared"]["outcomes"]
    verify(paths, _read(PLAN)["practice"], counts, ROOT, "budget")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "evidence", "blind", "report", "verify"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(mode="live", deck="practice", n=24, cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "verify":
        verify_repair()
    elif a.stage == "report":
        report()
    else:
        run(a)
