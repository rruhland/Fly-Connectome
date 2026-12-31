"""CL2105. Prior cuts and complete native response through one opponent answer."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
from unittest.mock import patch

from . import rally_depth105_margin_fit as teacher, rally_depth105_check as audit
from .rally_depth105_check import study,job,prior,io,ROOT,native
from .rally_depth105_play import live
from .rally_depth105_fit import fit as estimate, cases, PANEL, DETAILS, score

LOCAL = ROOT/"historical.json.gz"
RESPONSE = ROOT/"response.json.gz"
PROOF = ROOT/"response-check.json.gz"


def acquire():
    files = {Path(__file__),Path(live.__file__)}
    risk = io.checked(DETAILS,files)
    data = io.checked(teacher.OUT,files)
    assert np.array_equal(estimate(np.array([r["x"] for r in risk["rows"]]),
                                   np.array([r["signed"] for r in risk["rows"]])),risk["coef"])
    last = data["runs"][-1]
    assert last["selected"] == teacher.prior.order(last["checks"],
            np.array(last["fields"])[last["indices"]])[0]
    assert last["fields"][last["indices"][last["selected"]]] == data["mode"]
    io.save(study.MODEL,files,warning=risk["coef"],direction=data["mode"])


def local():
    from . import rival_symmetry_match as match, rival_floor_shadow as geometry
    files = {Path(__file__), Path(geometry.__file__)}
    io.checked(study.MODEL,files)
    weights = live.load(files)
    rows = []
    carry = None
    with match.native(files) as court, patch.object(io,"PANELS",PANEL):
        for r in cases(files):
            panel,i = r["index"]
            if i == 0:
                carry = live.Memory(weights,True)
            base = r["base"]
            p,m,t = io.offer(io.read(panel,i,files))
            variants = {}
            active = {}
            actions = np.asarray(base["tape"])
            for key,memory in (("online",carry),("acquired",live.Memory(weights,False))):
                actor = live.Opening(memory,court.limits)
                tape = actions.copy()
                for k,obs in enumerate(p["obs"][t:t+46]):
                    tape[k] = actor.step(actions[k],obs[1],r["f"] if not k else None,
                            stop=bool(np.any(base["pre"])) or m.get("recovery",-1)==m["tick"]+k)
                if actor.onset is not None:
                    assert actor.onset == r["k"]
                    active[key] = actor.amount
                    variants[key] = match.env.fixed(tape)
            results = {}
            if variants:
                results = court.run(r["state"],variants, heights=score.trial.HEIGHTS)
                geometry.measure(court,r["state"],results,46)
            results["prior"] = base
            for key in ("online","acquired"):
                if key not in results:
                    results[key] = base
            if r["x"] is not None:
                _,_,cue = carry.read(r["f"],r["x"])
                carry.result(cue,results["online"]["grades"][0]["win"])
            row = dict(index=r["index"], active=active,
                       results=results if active else dict(prior=base))
            rows.append(row)
            if active:
                print(r["index"],active,[(a["grades"][0]["win"],sum(g["win"] for g in a["grades"]))
                              for a in results.values()],flush=True)
        assert len(rows)==120
        io.save(LOCAL,files,rows=rows, checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    {"acquire":acquire,"local":local}[sys.argv[1]]()
