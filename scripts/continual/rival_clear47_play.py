"""CL2047. Replay only the confirmed CL2017 wide charges from recorded cut states."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import rival_lesson_practice as reference, rival_clear47 as contact
from .rival_lesson_practice import match, pilot, latent, guarded

ROOT = Path("artifacts/cl2047_rival_clear")
PLAN = ROOT / "PROTOCOL.md"
KNOWN = [22,0,9]


def evaluate(court, case, model, params):
    cut, p, t, m = case
    f, ref, code, _ = params
    zero = np.zeros(11)
    tape = latent.issue(zero, code, ref, f, court.limits)
    tasks = {"stock": reference.actor(court, model, case, params, zero),
             "support": pilot.Task(model, court.limits, p["obs"][t-1][2], "rim", tape, 46,
                                   contact.Support)}
    results = court.run(cut, tasks)
    stock = results["stock"]
    assert reference.check(stock, case)
    _, n = pilot.tape(p, t, m)
    active = min(n, len(stock["q"]), len(results["support"]["q"]))
    a,b = [np.array(row["tape"])[:active] for row in results.values()]
    ids = np.flatnonzero((a!=b).any(1))
    if not len(ids):
        assert stock["grades"] == results["support"]["grades"]
        return dict(index=reference.index(m), n=n, grades=stock["grades"])
    pilot.shadow.measure(court, cut, results, n)
    record = dict(index=reference.index(m), n=n, first=int(ids[0]), results=results)
    record["active"] = active
    pilot.describe(dict(record, branch="wide", native=stock["grades"][0]["win"]))
    return record


def run(name):
    t = process_time()
    files = {PLAN, Path(__file__), *[Path(m.__file__) for m in
            (reference, contact, pilot, pilot.shadow, guarded, latent, match)]}
    rows = []
    with match.native(files) as court:
        for case, model, params in reference.inputs(name, files):
            rows.append(evaluate(court, case, model, params))
        if name == "carry":
            assert any(r["index"]==KNOWN and "results" in r for r in rows)
        match.store(ROOT/f"{name}.json.gz",files,rows=rows,checks=court.checks,
                    elapsed=process_time()-t)
    print(name, len(rows), process_time()-t, flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    for name in sys.argv[1:]:
        run(name)
