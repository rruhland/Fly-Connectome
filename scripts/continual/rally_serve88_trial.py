"""CL2088. Matched opening prefixes and dense sensitivity of fixed actions."""
from pathlib import Path
import sys
import numpy as np

from . import rally_serve88_probe as probe, rival_patch as ordinary, rally_serve88_live as deploy
from .rally_serve88_probe import pre, fit
from .rally_serve88_fit import ROOT, source, live, history

HEIGHTS = (0., *(i*.25 for i in range(-8,9) if i))
RESULT = ROOT/"matched.json.gz"
NAMES = ("archive","current","student","late")


def model(files):
    data = source.checked(probe.PROBE,files)
    assert all(g["win"] for g in data["result"]["action"]["grades"])
    bank, skill = probe.model(files)
    if not deploy.MODEL.exists():
        source.save(deploy.MODEL,files|{Path(__file__),Path(deploy.__file__)},**vars(skill))
    source.checked(deploy.MODEL,files)
    loaded = deploy.load(files)
    for k,v in vars(loaded).items():
        np.testing.assert_array_equal(v,vars(skill)[k])
    return bank,loaded


def ordinary_movement(bank, home, limits, r, obs):
    class Actor:
        def __init__(self):
            self.home = home
        def decode(self, f, ref, bounds, role):
            return ordinary.motor.read((*bank, None), f, home, bounds), None
    revision = r["revision"]
    base = ordinary.Return(Actor(),np.array(r["choice"]["f"]),home,limits,
                           "opening","stock",revision["gain"],revision["length"])
    return np.array([base.issue(obs[k][1] if k in (0,4) else None) for k in range(46)])


def previous(bank, skill, case, limits):
    _, p, r, cue, start, _ = case
    player = live.prior.Opening(bank,skill.correction,limits)
    ref = np.array(p["obs"][0][3])
    pre = []
    for o in p["obs"][:cue]:
        u = player.issue(o[1],ref)
        u = np.zeros(5) if u is None else u
        pre.append(u)
        ref = np.clip(ref+limits[0]*u,limits[1],limits[2])
    assert not np.any(pre[:start["index"][1]])
    player.issue(p["obs"][cue][1],ref,np.asarray(r["choice"]["f"]))
    return player, np.array(pre[start["index"][1]:])


def evaluate(court, match, geometry, case, bank, skill):
    index,p,r,cue,start,end = case
    home = np.array(p["obs"][0][3])
    f = np.asarray(r["choice"]["f"])
    old, pre = previous(bank, skill, case, court.limits)
    plain = np.zeros_like(pre)
    grouping = {}
    states = {}
    paths = {}
    def state(increments):
        signature = increments.tobytes()
        if signature not in states:
            if np.array_equal(increments,np.array(p["actions"][start["index"][1]:cue])[:,:5]):
                out = end
                q = np.asarray([o[2] for o in p["obs"][start["index"][1]:cue+1]])
            else:
                out,error,q = court.advance(start,end,increments)
                assert not error
                q = np.asarray(q)
            states[signature] = out, q
        return states[signature]

    def assign(name, increments, tape):
        grouping[name] = grouping.get(name, name)
        for oldname,(a,b) in paths.items():
            if np.array_equal(increments,a) and np.array_equal(tape,b):
                grouping[name] = oldname
                return
        paths[name] = increments,tape

    base = ordinary_movement(bank,home,court.limits,r,p["obs"][cue:cue+5])
    current = old.tape if old.onset is not None else base
    assign("archive", pre if index[0] not in ("earlier","next") else plain,
           current if index[0] not in ("earlier","next") else base)
    assign("current",pre,current)
    for name in ("student","late"):
        actor, prior = probe.prefix(bank,court.limits,skill,case,name)
        if actor.onset is None:
            assign(name,pre,current)
        else:
            now,positions = state(prior)
            first = actor.issue(p["obs"][cue][1],positions[-1],now["ref"][:5],f)
            np.testing.assert_array_equal(first, actor.tape[0])
            assign(name,prior,actor.tape)
        if name == "student":
            onset, reserve = actor.onset, actor.reserve
            inbound = actor.inbound

    results = {}
    for name,(prefix,tape) in paths.items():
        now, positions = state(prefix)
        out = court.run(now, {"action":match.env.fixed(tape)}, heights=HEIGHTS)
        geometry.measure(court, now, out, 46)
        result = out["action"]
        assert len(result["q"]) >= 6
        result.update(pre=prefix.tolist(),poses=positions.tolist())
        results[name] = result
    archive = results["archive"]
    check = p["placements"]["delivered"][0]
    g = archive["grades"][0]
    assert (g["hit"], g["win"]) == (bool(check["near_contact"]),check["near_landed"]), index
    n = min(46,len(archive["q"]),len(p["obs"])-cue,r.get("recovery",r["tick"]+46)-r["tick"])
    if check["near_contact"]:
        n = min(n,check["near_contact"]["step"]-cue)
    np.testing.assert_allclose(archive["q"][:n],[o[2] for o in p["obs"][cue:cue+n]],atol=1.e-7,rtol=0.)
    issued = np.vstack((archive["pre"],archive["tape"][:n]))
    np.testing.assert_allclose(issued,np.array(p["actions"][start["index"][1]:cue+n])[:,:5],
                               atol=1.e-8,rtol=0.)
    return dict(index=index,cue=cue,begin=start["index"][1],onset=onset,old=old.onset,
                reserve=reserve, inbound=inbound, f=f, matched=len(issued), roles=grouping, results=results,
                bounce=check["near_bounce"]["ball"])


def run(panels=tuple(source.PANELS), output=RESULT):
    from . import rival_symmetry_match as match, rival_floor_shadow as geometry
    files = {Path(__file__),*(Path(m.__file__) for m in
             (fit,ordinary,ordinary.revision,ordinary.revision.cam,ordinary.revision.flight,geometry))}
    bank, skill = model(files)
    rows = []
    with match.native(files) as court:
        for case in pre.cases(panels,files):
            row = evaluate(court,match,geometry,case,bank,skill)
            rows.append(row)
            if len(rows)%12 == 0 or row["onset"] is not None:
                print(len(rows),row["index"],[(int(v["grades"][0]["win"]),
                    sum(g["win"] for g in v["grades"])) for v in row["results"].values()],
                    round(history.cpu(),2), flush=True)
        source.save(output,files,rows=rows,checks=court.checks,heights=HEIGHTS,
                    limits=court.limits,skill=vars(skill))


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    run()
