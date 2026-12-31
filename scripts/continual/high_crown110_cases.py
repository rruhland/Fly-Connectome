"""CL2110. Reconstruct the held high drive at an archived public cue."""
from pathlib import Path
import sys
from time import process_time
import gzip
import json

import numpy as np

from . import rival_arc72_trial as old, rival_balance76 as high
from .rival_arc72_trial import archive, replay, match, pins

ROOT = Path("artifacts/cl2110_high_crown")
PLAN = ROOT/"PROTOCOL.md"
PANEL = dict(old.DEV,
             renew=(ROOT.parent/"cl2071_rival_renew", "carry"),
             field=(ROOT.parent/"cl2077_rival_field", "carry"),
             recent=(ROOT.parent/"cl2095_rally_continuation", "carry"))
SEALED = dict(new=(ROOT.parent/"cl2100_rally_random", "carry"))


def cases(court, files, panels, bank, fitted):
    for name, (folder, role) in panels.items():
        for (_, _, state), p, t, m, _ in archive.cases(match, folder, role, files):
            if (m["trial"] or {}).get("branch") != "high_front":
                continue
            a = replay.prepare(bank, court.limits, p, t, m)
            n = match.check_start(p, m, t)
            packet = [o[1] for o in p["obs"][t:t+46]]
            drive = high.arc.Drive(a, fitted, "hold")
            if name in ("field", "recent", "new"):
                np.testing.assert_allclose(drive.tape[:n], np.asarray(p["actions"][t:t+n])[:, :5],
                                           atol=1.e-8, rtol=0.)
            e = p["placements"]["delivered"][m["j"]]
            row = dict(index=[name,m["i"],m["p"],m["j"]], n=n, flight=old.fingerprint(p,e),
                       f=a.f.tolist(), ref=a.arm.ref.tolist(), limits=court.limits.tolist(),
                       packet=packet, tape=drive.tape.tolist(), landed=e["near_landed"])
            yield row,state,drive


def pilot():
    files = {PLAN, Path(__file__), *(Path(m.__file__) for m in (old, archive, replay, match, high,
                old.high, old.high.motion, old.high.prior, match.witness)),
                Path(pins.__code__.co_filename)}
    bank, fitted = old.high.load(files), high.load(files)
    rows = []
    with match.native(files) as court:
        for row,state,drive in cases(court, files, PANEL, bank, fitted):
            base, = court.run(state, {"hold":match.env.fixed(drive.tape)}, heights=(0.,)).values()
            if row["index"][0] in ("field", "recent"):
                assert base["grades"][0]["win"] == row["landed"]
            rows.append(dict(**row, base=base, state={k:v.tolist() for k,v in state.items()}))
            print(row["index"], round(process_time(),1), flush=True)
    with (ROOT/"training.json.gz").open("xb") as h:
        h.write(gzip.compress(json.dumps(dict(rows=rows,pins=pins(files),cpu=process_time()),
                                        allow_nan=False, separators=(",",":")).encode(), mtime=0))


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    pilot()
