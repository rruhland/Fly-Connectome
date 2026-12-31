"""CL2088. Verify the earlier hypothesis on the short-warning development example."""
from pathlib import Path
import sys
import numpy as np

from . import rally_serve88_fit as fit, rally_serve88_pre as pre
from .rally_serve88_fit import ROOT,source,history

PROBE = ROOT/"outward.json.gz"


def model(files):
    files.update([Path(__file__),Path(pre.prior.__file__),Path(pre.__file__),ROOT/"PRIOR.md"])
    data = source.checked(fit.FIT,files)
    assert fit.select(data["rows"],data["directions"]) == data["selected"]
    bank, initial = fit.ingredients(files)
    initial.mode = np.array(data["directions"][data["selected"]])
    games = fit.archive.read(fit.archive.PRACTICE)["games"]
    return bank,pre.prior.learn(bank,initial,games)


def prefix(bank,limits,skill,case,role):
    _,p,_,cue,start,_ = case
    player = pre.prior.Opening(bank,limits,skill,suppress=role=="late")
    ref = np.array(p["obs"][0][3])
    commands = []
    for o in p["obs"][:cue]:
        u = player.issue(o[1],o[2],ref)
        if u is None:
            u = np.zeros(5)
        ref = np.clip(ref+limits[0]*u,limits[1],limits[2])
        commands.append(u)
    at = start["index"][1]
    assert not np.any(commands[:at])
    return player,np.array(commands[at:])


def run():
    from . import rival_symmetry_match as match
    files = set()
    bank,skill = model(files)
    case = next(c for c in pre.cases(("edge",),files) if c[0][1]==19)
    index,p,r,cue,start,end = case
    with match.native(files) as court:
        actor,prior = prefix(bank,court.limits,skill,case,"student")
        now,err,q = court.advance(start,end,prior)
        assert not err
        actor.issue(p["obs"][cue][1],q[-1],now["ref"][:5],r["choice"]["f"])
        out = court.run(now,dict(action=match.env.fixed(actor.tape)),heights=(0.,-2.,2.))
        print("cue",q[-1],now["ref"],court.limits,skill.projection)
        print(out["action"]["grades"])
        source.save(PROBE,files,index=index,prior=prior,q=q,ref=now["ref"],result=out,
                    skill=vars(skill),onset=actor.onset,inbound=actor.inbound,cue=cue)


if __name__=="__main__":
    sys.setrecursionlimit(8500)
    run()
