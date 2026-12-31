"""CL2015. Verify command integration on previously measured public frames."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_window_blend as blend, rival_window_player as player
from . import rival_pressure_aim as aim, rival_random as job
from .rally_rebuild_teacher import pins, read, cpu

OUT = blend.ROOT/"reissue.json"


def replay(who, game, i, records):
    uses = {}
    for p, k, j, req, _, trial, _ in blend.match.history.witness.windows(game):
        key = (i, k, j)
        if key in records:
            row = records.pop(key)
            answer = row["result"]["frozen"]
            start = req["tick"]
            steps = min(row["n"],len(answer["q"]))
            for t in range(steps):
                uses[start+t] = answer["tape"][t]
    views = dict(game["samples"])
    total = checked = 0
    peak = 0.
    for point in game["points"]:
        who.point()
        for obs, stock in zip(point["obs"], point["actions"], strict=True):
            receipt, x, q, ref = obs
            tick = who.ordinary.phase
            answer = who.step(receipt, x, np.asarray(q), np.asarray(ref), views.pop(tick, None))
            # After contact the native game can continue an active swing until
            # recovery. Never compare those extra writes with a stopped tape.
            if tick in uses:
                target = uses.pop(tick)
                checked += 1
            elif who.branch=="wide" and who.current and "medial" in who.current:
                total += 1
                continue
            else:
                target = stock[:5]
            error = float(np.max(abs(answer-target)))
            assert error<1.e-8, (i, tick, error)
            peak = max(peak,error)
            total += 1
    assert not views and not uses
    assert who.ordinary.requests==game["requests"]
    trials = [{k:v for k,v in r.items() if k!="medial"} for r in who.trials]
    assert trials==game["trials"] and who.samples==game["samples"]
    return dict(total=total, checked=checked, peak=peak)


def run():
    from . import intercept_games as study
    files = {Path(__file__), Path(player.__file__), Path(aim.__file__),
             Path(study.__file__),Path(job.__file__),Path(job.guard.__file__),blend.OUT}
    data = read(blend.OUT)
    assert pins(data["pins"])==data["pins"]
    prior = player.live.pressure.base.library(files, "settle")
    with np.load(aim.PRACTICE) as p:
        acquisition = aim.train(p)
    models = (prior, acquisition, "learned"), blend.prepare(acquisition, files)
    results = {}
    with study.context(), job.guard.supported():
        for panel in ("earlier", "next"):
            records = {tuple(r["index"]):r for r in data["panels"][panel]}
            ordinary = job.player("original", None)
            rows = []
            for i in range(24):
                path = aim.ROOT/f"{panel}-{i}.json.gz"
                files.add(path)
                archive = read(path)
                actor = player.Controller(ordinary, models)
                assert job.state(ordinary)==archive["before"]
                actor.begin((-1,1)[i%2])
                rows.append(replay(actor,archive["game"],i,records))
                assert job.state(ordinary)==archive["after"]
            assert not records
            results[panel] = rows
            print(panel,sum(r["checked"] for r in rows),max(r["peak"] for r in rows),flush=True)
    with OUT.open("x") as stream:
        json.dump(dict(panels=results,cpu=cpu(),pins=pins(files)),stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    sys.setrecursionlimit(7600)
    run()
