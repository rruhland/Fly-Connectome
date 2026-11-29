"""Check when the observable difficulty cue became available and whether it generalizes to ordinary control."""

import numpy as np

from . import tt151_motor_consolidation as credit
from .tt4_transfer_trial import _read, _write


def audit(path, *, audit_credit=False):
    data = _read(path)
    with np.load(credit.FIT) as f:
        risks = credit.Risks(f["states"], f["missed"])
        threshold = float(f["threshold"])
    cases = []
    gaps = []
    realtime = []
    for i, r in enumerate(data["rows"]):
        samples = list(credit.experiences(r))
        # Match real legal score count and all attempts where the rival had delivered.
        arrivals = [v for v in r["placements"]["delivered"] if v.get("near_bounce")]
        if len(samples) != len(arrivals):
            raise ValueError("Different observed receive count")
        previous_tick = 0
        scores = [z for z in r["score"]["shots"] if z["side"] == 1]
        n = 0
        for j, ((key, paid), arr) in enumerate(zip(samples, arrivals, strict=True)):
            if paid != bool(arr["near_landed"]):
                raise ValueError("Different outcome")
            end = next(
                (
                    int(e["step"])
                    for e in r["events"]
                    if paid
                    and e["kind"] == "legal_return"
                    and e["side"] == 1
                    and abs(e["time"] - scores[j]["landing"]) < 1e-7
                ),
                len(r["actions"]),
            )
            notes = [s for s in r["searches"] if previous_tick <= s["tick"] < end]
            triggered = False
            lead = None
            if key is not None:
                index = next(
                    (u for u, v in enumerate(notes) if v["p"][1] <= -0.88),
                    len(notes) - 1,
                )
                cue = notes[index]
                np.testing.assert_array_equal(
                    credit.observation(notes[: index + 1]), key
                )
                triggered = cue["p"][1] <= -0.88
                if arr.get("near_contact"):
                    lead = float(arr["near_contact"]["time"]) - cue["tick"] / 60.0
                    gaps.append(lead)
            miss = 1 - int(paid)
            prediction = risks.probability(key)
            base = (sum(risks.missed) + 1) / (len(risks.missed) + 2)
            cases.append((prediction, base, miss))
            n += int(paid and prediction >= threshold)
            if triggered and prediction >= 0.75:
                realtime.append((bool(paid), lead))
            risks.add(key, paid)
            previous_tick = end
        if audit_credit and (
            r["planner"].get("accepted_paid", 0) != n
            or r["planner"].get("observed_failure", 0) != sum(not v for _, v in samples)
        ):
            raise ValueError(
                "Offline reconstruction did not reproduce live acceptance or failure feedback"
            )
    a = np.asarray(cases)
    high = a[:, 0] >= threshold
    return dict(
        games=len(data["rows"]),
        high_confidence_alerts=dict(
            threshold=0.75,
            actual_crossing_required=True,
            arrivals=len(realtime),
            paid=sum(v for v, _ in realtime),
            touched=sum(t is not None for _, t in realtime),
            contact_lead_s=[t for _, t in realtime if t is not None],
        ),
        observed=len(cases),
        misses=int(a[:, 2].sum()),
        estimated_brier=np.mean((a[:, :2] - a[:, 2:3]) ** 2, axis=0).tolist(),
        high_risk=dict(offers=int(high.sum()), misses=int(a[high, 2].sum())),
        lower_risk=dict(offers=int((~high).sum()), misses=int(a[~high, 2].sum())),
        physical_contacts_measured=len(gaps),
        cue_before_contact=int((np.array(gaps) > 0).sum()),
        seconds_before_actual_contact=np.quantile(gaps, [0, 0.1, 0.5, 0.9, 1]).tolist(),
    )


def run():
    result = {}
    for k in ("teacher", "ordinary"):
        path = credit.comparison.ROOT / (k + ".json.gz")
        result[k] = audit(path)
    surprise = credit.ROOT / "surprise.json.gz"
    if len(_read(surprise)["rows"]) == 48:
        result["actual_selective_timing"] = audit(surprise, audit_credit=True)
    _write(credit.ROOT / "timing-check.json", result)


if __name__ == "__main__":
    run()
