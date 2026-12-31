"""CL2045. Physical movement practice. Frozen pre-contact commands only."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_reply45 as motion, rival_flight_practice as fast
from . import rival_clock38_history as source, rival_reversal_trial as archived
from .rival_clock38_history import save, checked, pins

ROOT = Path("artifacts/cl2045_rival_reply")
PLAN = ROOT/"PROTOCOL.md"
PRACTICE = ROOT/"movement.npz"
META = ROOT/"movement.json"


def paths(files):
    files.update([Path(__file__), PLAN, *[Path(p.__file__) for p in (motion, fast,
                  fast.lattice, source, archived, fast.match, fast.match.witness)]])


def cases(panel, files):
    return archived.cases(fast.match, source.ARCHIVE, panel, files)


def native(court, state, p, t, m, proposals):
    f = np.asarray(m["r"]["choice"]["f"])
    n = fast.match.check_start(p, m, t)
    assert n >= 12
    tape = np.zeros((46, 5))
    # Every proposed drive uses the same observed underlying waveform. Include
    # recorded follow-through until recovery, even for the original near miss.
    length = min(46, m["r"].get("recovery", m["r"]["tick"]+46)-m["r"]["tick"],
                 len(p["actions"])-t)
    tape[:length] = np.asarray(p["actions"][t:t+length])[:, :5]
    options = np.clip(tape+motion.rates(f, proposals, court.limits[0]), -.8, .8)
    np.testing.assert_array_equal(options[0], tape)
    grades = [fast.native(court, state, options, height=h) for h in (0., -.001, .001)]
    paid = p["placements"]["delivered"][m["j"]]
    assert bool(grades[0]["legal"][0]) == paid["near_landed"]
    assert bool(grades[0]["approach"][0, 18]) == bool(paid["near_contact"])
    return dict(key=[m["i"], m["p"], m["j"]], branch=m["trial"]["branch"], f=f,
                phases=n, nominal=tape, jerk=np.mean(np.diff(options, n=2, axis=1)**2, axis=(1,2)),
                legal=np.stack([r["legal"] for r in grades], axis=1),
                touch=np.stack([r["approach"][:, 18] > 0 for r in grades], axis=1),
                launch=grades[0]["exit"], landing=grades[0]["landing"])


def run(pilot):
    sys.setrecursionlimit(7800)
    files = set()
    paths(files)
    rows = []
    z = motion.probes()
    with fast.match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for (_, _, state), p, t, m, _ in cases("earlier", files):
            if not m["trial"] or m["trial"].get("branch") not in motion.HIGH:
                continue
            rows.append(native(court, state, p, t, m, z))
            r = rows[-1]
            print(r["key"], r["branch"], r["legal"].sum(0), round(process_time(), 1), flush=True)
            if len(rows) == 1:
                print("First departure", r["launch"][0], r["landing"][0], flush=True)
            if pilot and len(rows) == 3:
                return
    with PRACTICE.open("xb") as fp:
        np.savez_compressed(fp, z=z, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(PRACTICE)
    save(META, dict(practice=len(rows), directions=len(z), checks=3*len(rows)*len(z),
                    cpu=process_time(), pins=pins(files)))


if __name__ == "__main__":
    run("pilot" in sys.argv)
