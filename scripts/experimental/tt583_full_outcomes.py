"""Score paired complete games and opponent answers, with uncertainty over whole starts."""
import numpy as np

from . import tt583_center_whole as study
from .tt4_transfer_trial import _read, _write
from .tt_rally_credit import rally_outcomes


def measure():
    whole = study.whole
    deck = _read(whole.PLAN)["deck"]
    counts = []
    for index, card in enumerate(deck["assessment"]):
        row = {"id": card["id"], "width": card["exposure"]}
        for role in ("stock", "center"):
            tape = _read(whole.path("fresh", index, role))
            whole.A.S.match.verify_stream(tape, deck, index)
            outcomes = [r for p in tape["points"] for r in rally_outcomes(p["events"])]
            if sum(r["legal"] for r in outcomes) != tape["returns"]:
                raise ValueError("Native award mismatch")
            row[role] = [tape["returns"], sum(r["powered"] for r in outcomes)]
        counts.append(row)
    data = np.array([[r[k] for k in ("stock", "center")] for r in counts])
    scores, answers = data[:, :, 0], data[:, :, 1]
    rng = np.random.default_rng(58371)
    samples = []
    for width in sorted({r["width"] for r in counts}):
        indexes = np.array([i for i, r in enumerate(counts) if r["width"] == width])
        samples.append(rng.choice(indexes, size=(20000, len(indexes))))
    ids = np.concatenate(samples, axis=1)
    diffs = np.median(scores[ids, 1], axis=1) - np.median(scores[ids, 0], axis=1)
    bounds = lambda x: np.quantile(x, [.025, .975]).tolist()
    summary = {}
    for i, role in enumerate(("stock", "center")):
        s, a = scores[:, i], answers[:, i]
        summary[role] = dict(legal=int(s.sum()), opponent_answers=int(a.sum()),
                             opponent_misses=int((s-a).sum()), opponent_interval=bounds(a[ids].sum(1)/s[ids].sum(1)),
                             reached={k:int((s >= k).sum()) for k in (1, 5, 10, 20, 30, 100)})
    result = dict(summary=summary, rows=counts, median_difference_interval=bounds(diffs),
                  wins_ties_losses=[int((np.sign(scores[:,1]-scores[:,0]) == k).sum()) for k in (1, 0, -1)],
                  uncertainty="20,000 whole-streak paired bootstraps, stratified by assigned width")
    _write(whole.ROOT / "paired-full-outcomes.json", result)
    print({k:v for k,v in result.items() if k != "rows"})


if __name__ == "__main__":
    measure()
