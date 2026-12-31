"""CL2034 reissue each changed command from the original history up to intervention."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import rival_reversal_live as live, rival_reversal_encoder as enc
from .rival_reversal_score import ROOT, checked, result, pins, arm


def reissue(panel, files):
    if panel == "carry":
        from . import rival_reversal_lock as seal
        seal.check(files)
    movement = checked(ROOT / "movement.json", files)
    d = checked(ROOT / f"{panel}.json.gz", files)
    prior = enc.prior(files)
    actors = {name: live.Reversal(prior, movement["direction"], name) for name in arm.ROLES}
    data = {tuple(r["index"]): r for r in d["rows"]}
    folder = enc.ARCHIVE if panel != "carry" else ROOT.parent / "cl2028_rival_fresh"
    calls = 0
    for i, g in enumerate(enc.games(folder, panel, files)):
        for actor in actors.values():
            actor.begin()
        offset = 0
        for p in g["points"]:
            offers = [r for r in g["requests"] if offset <= r["tick"] < offset + len(p["obs"])]
            for j, r in enumerate(offers):
                row = data.pop((i, p["point_index"], j), None)
                if row is None:
                    continue
                t = r["tick"] - offset
                stock = result(row, "stock")
                for name, actor in actors.items():
                    actor.cue(r["choice"]["f"])
                    changed = result(row, name)
                    n = min(len(stock["q"]), len(changed["q"]), row["n"], 46)
                    # Follow history through the observation update on the original arm.
                    # Never substitute a modified encoder observation into that history.
                    for k, (_, x, q, ref) in enumerate(p["obs"][t:t+46]):
                        u = actor.step(x, q, ref, np.asarray(stock["tape"][k]))
                        if k == actor.start:
                            if name == "carry":
                                assert actor.memory.n == row["sample"]["history"]
                                assert actor.prediction == row["sample"]["prediction"]["carry"]
                            assert actor.weight == row["sample"]["strength"][name]
                        if k < n:
                            np.testing.assert_array_equal(u, changed["tape"][k])
                            calls += 1
            offset += len(p["obs"])
    assert not data
    return dict(rows=len(d["rows"]), matched_commands=calls, history=actors["carry"].memory.n)


if __name__ == "__main__":
    panel = sys.argv[1]
    if panel not in ("earlier", "next", "carry"):
        raise ValueError(panel)
    files = {Path(__file__), Path(live.__file__), Path(checked.__code__.co_filename)}
    audit = reissue(panel, files)
    with (ROOT / f"reissue-{panel}.json").open("x") as f:
        json.dump(dict(audit, pins=pins(files), cpu=process_time()), f, indent=2)
        f.write("\n")
    print(audit)
