"""CL2024. Compare fixed timing controls and the locked model through additional heights."""
from pathlib import Path
import json
import sys
import numpy as np

from . import rival_open_hold as hold, rival_open_trial as trial
from .rival_open_hold import ROOT, live, base

ROLES = ("stock", "lag", "late_adjust", "lead", "rear", "learned")
HEIGHTS = (0., -1., 1., *(k/4 for k in range(-8, 9) if k not in (-4, 0, 4)))
RESULT = ROOT / "matched.json.gz"


def evaluate(court, sample, bank, direction):
    from . import rival_symmetry_match as match, rival_patch_trial as check
    idx, p, r, cue, start, guess, before, end = sample
    home = np.array(p["obs"][0][3])[:5]
    f = np.array(r["choice"]["f"])
    n = cue - start
    answer = {}
    for roles, lag in ((ROLES[:3], 1.5), (ROLES[3:4], 0.), (ROLES[4:], 1.5)):
        early = roles[0] != "stock"
        prefix = live.rear(bank, home, guess, home, court.limits, lag=lag)[:n] if early else np.zeros((n,5))
        state, fault, history = court.advance(before, end, prefix)
        assert not fault
        ref = state["ref"][:5]
        actors = {}
        for k in roles:
            if k == "stock":
                assert r["revision"]["length"] > 4
                tape = live.motor.intercept_memory.read((*bank, None), f, home, court.limits)
                reference = trial.stock(sample)
                through = np.flatnonzero(np.any(reference, axis=1))[-1]+1
                np.testing.assert_allclose(tape[:through], reference[:through], rtol=0., atol=1e-8)
            else:
                adj = direction if k in ("learned", "late_adjust") else None
                tape = live.rear(bank, home, f, ref, court.limits, direction=adj, lag=lag)
            actors[k] = match.env.fixed(tape)
        for k, result in court.run(state, actors, heights=HEIGHTS).items():
            grade = result["grades"][0]
            if k == "stock":
                old = p["placements"]["delivered"][0]
                assert (grade["hit"], grade["win"]) == (bool(old["near_contact"]), old["near_landed"])
                count = min(len(result["q"]), 46)
                if grade["hit"]:
                    count = min(count, old["near_contact"]["step"] - cue)
                np.testing.assert_allclose(result["q"][:count], [x[2][:5] for x in p["obs"][cue:cue+count]],
                                           rtol=0., atol=1e-7)
            result.update(pre=prefix.tolist(), poses=np.asarray(history).tolist(), ref=ref.tolist(),
                          guard=check.guard(court, state, result))
            answer[k] = result
    return dict(index=idx, cue=cue, start=start, f=f.tolist(), guess=guess.tolist(), results=answer)


def run():
    from . import rival_symmetry_match as match
    files = {Path(__file__)}
    assert not RESULT.exists()
    direction = live.load(files)
    bank = trial.models(files)[1]
    rows = []
    with match.native(files) as court:
        for panel in ("development", "held"):
            for sample in trial.cases(panel, files):
                row = evaluate(court, sample, bank, direction)
                rows.append(row)
                print(row["index"], [(int(g["grades"][0]["win"]),
                       sum(h["win"] for h in g["grades"])) for g in row["results"].values()],
                      round(match.env.cpu(), 1), flush=True)
        match.store(RESULT, files, rows=rows, heights=HEIGHTS, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
