"""Extract the same public conditions from verified historical TT2260 approaches."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
from . import rally_action91_live as live
from . import rival_random_witness as archive
from . import rival_symmetry_match as match
from .crosscourt118_cases import GROUPS, CHECK, write, read

ROOT = Path("artifacts/cl2126_match_skill")
PLAN = ROOT / "PROTOCOL.md"
PRACTICE = ROOT / "acquisition.json.gz"
ACQUIRE, DEVELOP = GROUPS[:4], GROUPS[4:]
PILOT = (("cl2077_rival_field", ("carry",)),)


def source(groups, files, seen):
    files.update([PLAN, Path(__file__), Path(archive.__file__), Path(match.__file__),
                  Path(write.__code__.co_filename), Path(match.pins.__code__.co_filename),
                  Path(archive.read.__code__.co_filename), Path(archive.earlier.digest.__code__.co_filename)])
    for name, roles in groups:
        folder = Path("artifacts") / name
        for role in roles:
            paths = [folder/f"{role}-{i}.json.gz" for i in range(48 if name.startswith("cl2109") else 24)]
            files.update(paths)
            records = archive.examples(paths, folder/f"{role}.json", folder/f"cuts-{role}.npz", files)
            for (_, _, state), p, t, m, _ in records:
                if not m["j"]:
                    continue
                branch = m["trial"].get("branch", "wait")
                if branch not in ("rejoin", "wait"):
                    continue
                n = match.check_start(p, m, t)
                assert n > 4
                obs = p["obs"][t:t+46]
                a = p["actions"][t-1:t+46]
                view = dict(f=m["r"]["choice"]["f"], x=[o[1] for o in obs[:5]],
                            prev=p["obs"][t-1][2][:5], last=a[0][:5],
                            q=obs[0][2][:5], ref=obs[0][3][:5])
                digest = sha256(json.dumps(view, allow_nan=False).encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                index = [name[2:6], role, m["i"], m["p"], m["j"]]
                event = p["placements"]["delivered"][m["j"]]
                tape = np.zeros((46, 5))
                tape[:len(a)-1] = np.array(a[1:])[:, :5]
                row = dict(key=digest, index=index, branch=branch, public=view, n=n,
                           won=bool(event["near_landed"]), hit=bool(event["near_contact"]))
                yield row, state, tape, obs


def acquire():
    files, seen, rows = set(), set(), []
    model = live.load(files)
    for row, _, tape, obs in source(ACQUIRE, files, seen):
        n = row["n"]
        q = np.array([o[2][:5] for o in obs])
        ref = np.array([o[3][:5] for o in obs])
        x = [o[1] for o in obs]
        f = row["public"]["f"]
        vision = live.motor.vision
        feature = vision.glimpse(f, x[:5])
        predicted = f if feature is None else model.eye.predict(feature)
        measured = vision.transit.cam.measurement(x)
        row.update(q=q, ref=ref, x=x, prior=tape[:n], predicted=predicted,
                   measured=None if measured is None else measured[1])
        rows.append(row)
    write(PRACTICE, files, rows=rows, cpu=process_time())
    for b in ("rejoin", "wait"):
        r = [s for s in rows if s["branch"] == b]
        z = [np.subtract(s["predicted"], s["measured"]) for s in r if s["measured"] is not None]
        print(b, len(r), sum(s["won"] for s in r), len(z), np.round(np.quantile(np.abs(z), [.5, .9], axis=0), 4))
    print("cpu", process_time(), flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(9000)
    acquire()
