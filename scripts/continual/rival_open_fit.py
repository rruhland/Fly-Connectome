"""CL2024. A single common symmetric offset acquired on six historical first offers."""
from pathlib import Path
import sys
import numpy as np

from . import rival_lattice as lattice, rival_open_trial as trial
from .rival_open_trial import ROOT, base

PLAN = ROOT / "PRACTICE.md"
LOCK = "ea7f26bdac5af0d703acdd8380c6765bf0493766c44ea5e8569edd5679c48620"
PRACTICE = ROOT / "practice.json.gz"


def select(rows, perturb):
    wins = np.asarray([r["wins"] for r in rows], dtype=int)
    stable = np.all(wins, axis=2).sum(0)
    total = wins.sum((0, 2))
    radius = np.max([r["radius"] for r in rows], axis=0)
    return min(range(len(perturb)), key=lambda j: (-stable[j], -total[j], radius[j], np.linalg.norm(perturb[j])))


def run():
    from . import rival_symmetry_match as match
    assert __debug__ and base.digest(PLAN) == LOCK
    assert not PRACTICE.exists()
    initial = ROOT / "development.json.gz"
    archive = base.read(initial)
    assert archive["pins"] == match.pins(archive["pins"])
    files = {Path(__file__), Path(lattice.__file__), PLAN, initial, *map(Path, archive["pins"])}
    models = trial.models(files)
    perturb = .7 * lattice.fields(np.random.default_rng(2024))
    rows = []
    with match.native(files) as court:
        for sample, old in zip(trial.cases("development", files), archive["rows"], strict=True):
            idx, p, r, *_ = sample
            f = np.asarray(r["choice"]["f"])
            state, _, _, z = trial.prepare(court, sample, models, "rear")
            actors = {j: match.env.fixed(lattice.issue(offset, z, state["ref"][:5], f, court.limits))
                      for j, offset in enumerate(perturb)}
            out = list(court.run(state, actors).values())
            assert out[0]["grades"] == old["results"]["rear"]["grades"]
            rows.append(dict(index=idx, wins=[[g["win"] for g in v["grades"]] for v in out],
                             radius=[g["exit"][8] if g["hit"] else 1.
                                     for v in out for g in v["grades"][:1]]))
            print(idx, np.all(rows[-1]["wins"], axis=1).sum(), round(match.env.cpu(), 1), flush=True)
        j = select(rows, perturb)
        print("selection", j, [r["wins"][j] for r in rows], [r["radius"][j] for r in rows], flush=True)
        match.store(PRACTICE, files, rows=rows, selected=j, checks=court.checks, directions=perturb.tolist())


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run()
