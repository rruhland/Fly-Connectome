"""Choose a delayed direct correction from the original or refreshed public observation."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt583_local_memory as memory
from . import tt586_late_reobservation as study
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = study.ROOT
PLAN = ROOT / "choice-protocol.json"
FLOORS = np.r_[[.06,.06,.06,.25,.25,.25], np.full(5,.04), np.full(5,.025), np.full(5,.01)]


def seal():
    if PLAN.exists():
        return _read(PLAN)
    practiced = {c["parent_id"] for c in study.seal()["cases"]}
    available = [c for c in study.intake.expanded.check()["practice"] if c["parent_id"] not in practiced]
    held = []
    for width in ("compact", "lateral"):
        rows = sorted((c for c in available if c["width"] == width),
                      key=lambda c: digest_json([586021, c["id"]]))
        held.extend(rows[:12])
    if len({c["parent_id"] for c in held}) != 24:
        raise ValueError("Require 24 independent test parents")
    plan = dict(cases=held, source=_hash(Path(__file__)), authority=_hash(study.PLAN),
                question="With identical timing, actions and prior practice, does new optical/body evidence improve which "
                         "direct correction to use? Inspect complete games only if late selection beats both stock and "
                         "early selection in legal returns, and saves more held faults than paid returns it spoils.")
    _write(PLAN,plan)
    return plan


def state(cut, seen, tag):
    if tag == "early":
        return memory.public_state(cut)
    right = seen[study.DELAY]
    if right["x"] is None:
        return None
    a = np.asarray(right["x"])
    initial = np.asarray(cut["x"])
    # The two measured velocities capture the change across the observed approach.
    return np.r_[memory.public_state(dict(right, prev=seen[study.DELAY-1]["q"])), a[3:6]-initial[3:6]]


def checkpoint():
    if not _read(ROOT/"authority.json")["advance"]:
        raise ValueError("Delayed muscle correction failed physical authority")
    models = {}
    for tag in ("early", "late"):
        rows = []
        for i,c in enumerate(study.seal()["cases"]):
            r = _read(ROOT/f"case-{i:02d}.json.gz")
            cut = study.intake.archive(c,0)["cut"]
            x = state(cut,r["public_prefix"],tag)
            if x is None:
                continue
            base = r["reference"]
            actual = [base]+[r["options"][str(k)]["late"]["target"] for k in study.MODES[1:]]
            gains = []
            for a in actual:
                g = int(a["legal"])-int(base["legal"])
                if a["powered"] and base["powered"] and a["next_legal"] is not None and base["next_legal"] is not None:
                    g = .35 * (int(a["next_legal"])-int(base["next_legal"]))
                gains.append(g)
            rows.append(dict(id=c["id"],x=x.tolist(),y=gains))
        xs = np.array([r["x"] for r in rows])
        floors = FLOORS if tag == "early" else np.r_[FLOORS,[.25,.25,.25]]
        scale = np.maximum(np.quantile(xs,.75,axis=0)-np.quantile(xs,.25,axis=0),floors)
        models[tag] = dict(rows=rows, scale=scale.tolist())
    _write(ROOT/"choice-checkpoint.json",models)
    return models


def choice(model,x):
    if x is None:
        return 0
    rows = [dict(id=r["id"],x=np.asarray(r["x"]),y=np.asarray(r["y"])) for r in model["rows"]]
    return study.MODES[memory.decide(rows,x,np.asarray(model["scale"]))]


def run(core):
    p = seal()
    if p["source"] != _hash(Path(__file__)):
        raise ValueError("Sealed method changed")
    models = _read(ROOT/"choice-checkpoint.json")
    arena = study.intake.A
    old = _read(arena.skill.MODEL)
    arena.S.C.worker([core])
    for i,c in enumerate(p["cases"]):
        path = ROOT / f"held-{i:02d}.json.gz"
        if path.exists():
            continue
        base = study.intake.archive(c,0)
        prefix = base["public_suffix"][:study.DELAY+1]
        choices = {tag: choice(m,state(base["cut"],prefix,tag)) for tag,m in models.items()}
        results = {0:base["target"]}
        receipts = {}
        with patch.object(arena.S.M.C.core,"draw",arena.DRAW), arena.S.C.NEAR.local.partner.enabled([]):
            snap = arena.snapshot(c) if any(choices.values()) else None
            for k in sorted(set(choices.values())-{0}):
                motor = study.Delay(study.intake.expanded.T.Motor(snap,study.intake.expanded.T.INTENTS[k],old))
                with patch.object(arena.skill,"direct",motor):
                    trial = arena.branch(c,"paired",None,{"paired":None},snap)
                if trial["actual_suffix"][:study.DELAY] != base["actual_suffix"][:study.DELAY]:
                    raise ValueError("Command prefix differs")
                if any(any(r[f]!=s[f] for f in ("t","x","q","ref")) for r,s in zip(prefix,trial["public_suffix"],strict=False)):
                    raise ValueError("Action selection saw a different ball or body")
                if trial["target"]["incoming"] != base["target"]["incoming"]:
                    raise ValueError("Different scored physical arrival")
                receipts[k] = trial
                results[k] = trial["target"]
        _write(path,dict(id=c["id"],initial=base["target"],choices=choices,
                         outcome={tag:results[k] for tag,k in choices.items()},trials=receipts))
        print(i,c["id"],choices,flush=True)


def report():
    rows = [_read(ROOT/f"held-{i:02d}.json.gz") for i in range(len(seal()["cases"]))]
    result = {}
    for tag in ("stock","early","late"):
        targets = [r["initial"] if tag=="stock" else r["outcome"][tag] for r in rows]
        result[tag] = dict(paid=sum(r["legal"] for r in targets), answered=sum(r["powered"] for r in targets),
                           following=sum(r["next_legal"] is True for r in targets),
                           saved=sum(a["legal"] and not r["initial"]["legal"] for a,r in zip(targets,rows)),
                           spoiled=sum(not a["legal"] and r["initial"]["legal"] for a,r in zip(targets,rows)))
    out = dict(roles=result,n=len(rows),advance=result["late"]["paid"]>max(result[k]["paid"] for k in ("stock","early")))
    _write(ROOT/"held-results.json",out)
    print(out)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","checkpoint","run","report"))
    cli.add_argument("--core",type=int,default=1)
    a = cli.parse_args()
    run(a.core) if a.mode=="run" else globals()[a.mode]()
