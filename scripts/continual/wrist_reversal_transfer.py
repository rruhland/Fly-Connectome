"""CL1828 follow-up. Screen the achieved-rate change on held landing films."""
import json
from pathlib import Path

import numpy as np

from . import wrist_reversal_room as room, wrist_reversal_results as report
from .wrist_reversal_room import ROOT, MODEL, old, pair, previous, screen, src

RESULT = ROOT/"transfer.json.gz"


def load():
    data = json.loads(MODEL.read_bytes())
    assert src.pins(list(map(Path, data["pins"]))) == data["pins"]
    return np.asarray(data["w"]), data["logs"][-1]


def contrasts(w):
    wrist = np.zeros_like(w)
    wrist[:, 2] = w[:, 2]
    return dict(original=np.zeros_like(w), wrist=wrist, others=w-wrist, full=w)


def summarize(rows, training):
    result = {k:report.scores(rows, k, "original") for k in rows[0]["motion"]}
    first, last = training["training"]
    a, b = result["original"], result["full"]
    return dict(stats=result, trained=last-first,
                contacts=report.contact(rows, tuple(result)),
                advance=(last >= first+2 and b["n"] >= a["n"] and b["through"][0] >= a["through"][0]))


def main():
    files = [*room.inputs(), MODEL, Path(__file__), Path(room.__file__), Path(report.__file__)]
    w, training = load()
    params = contrasts(w)
    rows = []
    constants = old.archive.sim.constants()
    with room.runtime() as (play, sim):
        for e, ref in room.samples(files, previous.load(), "varied", constants):
            p, = e["p"]
            x = room.apply(e["landing"], e["phase"], np.stack(list(params.values())))
            u, q = play(p, e, x, np.repeat(e["state"][None], len(x), axis=0), detail=True)
            np.testing.assert_array_equal(u[0], e["tape"])
            data, _ = screen.measure(e, p, u, q, sim, params)
            for record in data.values():
                record["contacts"] = [c.tolist() if c is not None else None for c in record["contacts"]]
            for k in ("phases", "high_phases"):
                np.testing.assert_array_equal(data["original"][k], ref["reset"][k])
            rows.append(dict(motion=data, seed=ref["seed"], panel="varied", group=e["group"]))
    assert len(rows) == 12
    out = summarize(rows, training)
    print("practice change", out["trained"], "advance", out["advance"], flush=True)
    for role, v in out["stats"].items():
        print(role, v["n"], v["floor"], v["measured"], flush=True)
    previous.base.write(RESULT, dict(out, rows=rows, cpu=pair.cpu(), pins=src.pins(files)))


if __name__ == "__main__":
    main()
