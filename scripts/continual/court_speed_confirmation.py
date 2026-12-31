"""CL1989. Run CL1970's complete native verifier, once per isolated process."""
from contextlib import nullcontext
import json
import os
import sys
from time import perf_counter
from .court_speed_bench import ROOT, PLAN, SOURCE, cpu, fingerprint, sha


def run(mode):
    t = perf_counter()
    sys.setrecursionlimit(7500)
    if not __debug__ or len(os.sched_getaffinity(0)) != 1 or sha(ROOT/"PROTOCOL.md") != PLAN:
        raise RuntimeError("Expected one core, original protocol and assertions on")
    if mode == "stock":
        engine = nullcontext()
    elif mode == "loops":
        from . import court_speed_loops
        engine = court_speed_loops.enabled()
    else:
        raise ValueError(mode)
    from . import rival_games_witness as witness

    paths = [ROOT/f"tapes_full/high-{i}.json.gz" for i in range(24)]
    target = ROOT/f"full_{mode}_proofs.json"
    with engine as counts:
        witness.verify(paths, witness.earlier.DECK, target)
    elapsed, duration = perf_counter()-t, cpu()
    rows = json.loads(target.read_bytes())["rows"]
    expected = json.loads((SOURCE/"high.json").read_bytes())["rows"]
    if len(rows) != 24 or fingerprint(rows) != fingerprint(expected):
        raise ValueError("Native reproduction failed")
    result = dict(mode=mode, wall=elapsed, cpu=duration, loops=counts, proof=sha(target),
                  source=sha(SOURCE/"high.json"), games=len(rows), records=fingerprint(rows))
    with (ROOT/f"full_{mode}.json").open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")
    print(result, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
