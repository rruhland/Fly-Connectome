"""CL2088. Fit one continuous residual under measured remaining joint demand."""
from pathlib import Path
import sys
import numpy as np

from . import rally_serve88_archive as source, rally_serve88 as live
from . import rally_reuse_screen as archive
from .rally_serve88_archive import ROOT, PLAN, history

FIT = ROOT/"practice.json.gz"


def ingredients(files):
    old = live.prior
    files.update([Path(__file__), PLAN, ROOT/"PRACTICE.md", *archive.TRAIN, archive.PRACTICE,
                  *(Path(m.__file__) for m in (live,source,archive,history,old,old.motor,old.lattice,
                   old.motor.intercept_memory,old.motor.posture_reserve,old.motor.arrival_clock,live.practice))])
    initial = live.learn(archive.read(archive.PRACTICE)["games"], old.load(files))
    return archive.bank(), initial


def prefix(bank, limits, skill, case, role):
    _,p,_,cue,start,_ = case
    player = live.Opening(bank, limits, skill, suppress=role=="late")
    ref = np.array(p["obs"][0][3])
    commands = []
    for k, o in enumerate(p["obs"][:cue]):
        u = player.issue(o[1], o[2], ref)
        if u is None:
            u = np.zeros(5)
        ref = np.clip(ref+limits[0]*u, limits[1], limits[2])
        commands.append(u)
    at = start["index"][1]
    assert not np.any(commands[:at])
    return player, np.array(commands[at:])


def probes():
    rng = np.random.default_rng(208800)
    fields = np.vstack((np.eye(11), rng.normal(0., .92, (21,11))))
    return np.vstack((np.zeros(11), fields, -fields))


def select(rows, directions):
    wins = np.asarray([r["wins"] for r in rows],dtype=int)
    common = wins.min(2).sum(0)
    nominal = wins[:,:,0].sum(0)
    total = wins.sum((0,2))
    radii = np.max([r["radii"] for r in rows],axis=0)
    return min(range(len(directions)),key=lambda i:(-common[i],-nominal[i],-total[i],
               radii[i],np.linalg.norm(directions[i])))


def acquire():
    from . import rival_symmetry_match as match
    files = set()
    bank, skill = ingredients(files)
    directions = probes()
    rows = []
    with match.native(files) as court:
        for case in source.cases(source.DEV, files):
            index,p,r,cue,start,end = case
            actor, pre = prefix(bank,court.limits,skill,case,"student")
            if actor.onset is None:
                continue
            state, reason, q = court.advance(start,end,pre)
            assert not reason
            proposal = {}
            order = []
            duplicates = {}
            for i, mode in enumerate(directions):
                skill.mode = mode
                u, amount = live.finish(bank,actor.home,court.limits,skill,
                    np.array(r["choice"]["f"]),np.array(q[-1]),state["ref"][:5],pre[-1])
                k = duplicates.setdefault(u.tobytes(),i)
                order.append(k)
                if k == i:
                    proposal[i] = match.env.fixed(u)
            out = court.run(state,proposal,heights=(0.,-2.,2.))
            grades = [out[k]["grades"] for k in order]
            wins = np.array([[a["win"] for a in g] for g in grades])
            radii = [g[0]["exit"][8] if g[0]["hit"] else 1. for g in grades]
            rows.append(dict(index=index, earlier=cue-actor.onset, reserve=amount,
                             wins=wins, radii=radii, nominal=[g[0] for g in grades]))
            print(index, cue-actor.onset, round(amount,2), wins[0], wins[:,0].sum(),
                  wins.min(1).sum(), round(history.cpu(),1), flush=True)
        chosen = select(rows, directions)
        source.save(FIT,files,rows=rows,checks=court.checks,directions=directions,
                    selected=chosen,speed=skill.speed,lag=skill.lag)
        print("selected", chosen, np.sum([r["wins"][chosen] for r in rows],0), history.cpu())


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    acquire()
