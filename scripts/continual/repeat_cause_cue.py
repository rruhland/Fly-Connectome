"""CL1714 exploratory. When could two public marks identify the direction?"""
import json
from pathlib import Path
import resource
from time import process_time
from unittest.mock import patch

import numpy as np

from .repeat_cause import FILMS, TAPES, ROOT, PLAYERS, pins, read


def cues(trace):
    first = None
    for t in trace:
        if not t["choice"]:
            continue
        for p in t["obs"]["samples"]:
            if p is None:
                continue
            if first is None:
                if p["vz"] > 0:
                    first = p
            elif p["t"] > first["t"]:
                return t["i"], first["y"], (p["y"] - first["y"]) / (p["t"] - first["t"])
    return None


def analyze():
    from . import sliding_impact as fork
    result = ROOT / "results.json.gz"
    data = read(result)
    assert pins(map(Path, data["pins"])) == data["pins"]
    files = [Path(__file__), result, FILMS, TAPES]
    cues_by_id = {}
    for g in range(4):
        f = ROOT.parent / f"cl1693_response_trial/erase-{g}.json.gz"
        files.append(f)
        cues_by_id.update({r["seed"]: cues(r["trace"]) for r in read(f)[:-1]})
    # Radius is an output only. Store outgoing y velocity there for this audit.
    source = fork.source()
    assert source.count("hit[2]=r;") == 1
    source = source.replace("hit[2]=r;", "hit[2]=v[1];")
    films = {r["seed"]: r for r in read(FILMS)["rows"]}
    out = []
    with patch.object(fork, "source", return_value=source), fork.runtime() as sim:
        for i, r in enumerate(read(TAPES)["data"]["switch"]):
            f = films[r["seed"]]
            p = np.array(f["params"])
            p[31:58] = r["response"]
            u = np.repeat(np.array(f["tape"])[None], len(PLAYERS), axis=0)
            u[:, :, 1:4] = r["pitch"]
            h = sim(p, u)
            for j, actor in enumerate(PLAYERS):
                z = data["rows"]["switch"][i * len(PLAYERS) + j]
                assert (z["actor"], z["seed"]) == (actor, r["seed"])
                if z["level"] < .7 or r["hits"][j] < 1:
                    continue
                cue = cues_by_id[r["seed"]]
                time = float(h[j, 1, 3])
                gain = r["hits"][j] == 1 and z["scores"]["y"]["hits"] >= 2
                out.append(dict(actor=actor, seed=r["seed"], arm=z["arm"], pair_gain=gain,
                                vy=float(h[j, 1, 2]), cue=cue,
                                lead_ms=1000 * (time - cue[0] / 30) if cue else None,
                                fixed_time_min=max(0., z["missed"][2] - .076) / z["gap"] if gain else None))
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = process_time() + child.ru_utime + child.ru_stime
    return dict(rows=out, pins=pins(files), cpu=cpu)


if __name__ == "__main__":
    audit = analyze()
    with (ROOT / "cue.json").open("x") as f:
        json.dump(audit, f, allow_nan=False)
        f.write("\n")
