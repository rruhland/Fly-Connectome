"""CL1869. Reconstruct joint commands, body, contacts and timing stress for each response."""
from pathlib import Path
import numpy as np

from . import cycle_entry as study
from .cycle_entry import ROOT, PLAYER, pair, sessions, governor, old, films, original

verifier = original.original
RESULT = ROOT/"results.json.gz"
ROLES = ("landing","governed","join")


def stop(r):
    return next((j for j,t in enumerate(r["trace"][16:]) if t["stopped"]),59)


def reconstruct(slot, r, role, p, state, law, fit, end, play, sim):
    e = pair.example(slot,r,p,"active")
    x = pair.fit.baseline(e)
    if role in ("landing","join"):
        x = PLAYER.fit.apply(e,x,PLAYER.fit.basis(e),PLAYER.fit.projection(e["frames"]),
                             np.asarray(law["landing"])[None])[0]
    if role in ("governed","join"):
        x,j,_,_ = governor.screen.control(x,e["frames"],"governed",fit)
        assert study.entry(r)==(None if j is None else j+e["r"]["start"]+1)
    u,q = play(p,e,x[None],state[None].copy())
    pair.common.validate(e,u)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0,:,:3],[t["measured"][1:4] for t in r["trace"][16:]],rtol=0.,atol=1.e-8)
    h = sim(p,u,e["setup"])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               rtol=0.,atol=1.e-7)
    n,high = pair.common.grade(sim,e,u)
    for cut,counts in ((45,n),(50,high)):
        assert old.check.count(r,cut)==counts[6,0]
    return verifier.record(r,dict(phases=n[:,0],high_phases=high[:,0]),end)


def first(a,b):
    changed = verifier.prefix(a,b)
    return None if changed is None else changed+1


def one(name,i,law,fit,constants,files,play,sim):
    kind = study.mode(name,i)
    slot = i if kind=="select" else i%24
    with study.config(name,i,law):
        if kind=="select":
            r,proof,_,_ = old.verify(slot,kind,files)
            assert not proof["removed"] and r["level"] is None and not any(t["started"] for t in r["trace"])
            return dict(seed=r["seed"],proof=proof,cpu=proof["cpu"])
        paths = dict(landing=study.donor(name,i),governed=study.cyclic(name,i))
        if name=="original":
            paths["prior"] = study.prior(name,i)
        files.extend(paths.values())
        records = {k:pair.read(path)[0] for k,path in paths.items()}
        a,b = records["landing"],records["governed"]
        onset = study.entry(a)
        if onset is None:
            c,proof,state = a,None,old.audit.initial(a)["table"]
        else:
            c,proof,_,state = old.verify(slot,kind,files)
            assert not proof["removed"]
        records["join"] = c
        p = old.mechanics(slot,a,constants)
        for r in records.values():
            # The initial state depends exclusively on these fields, checked once above.
            assert r["prefix"]==c["prefix"] and r["idle"]==c["idle"]
        change = first(a,c)
        assert study.entry(c)==onset and (change is None or change>=onset)
        earlier = first(a,b)
        revision = next((t["i"] for t in study.frames(a) if t["choice"]["ratio"]!=.55),None)
        row = dict(panel=name,i=i,seed=a["seed"],entry=onset,first=change,earlier=earlier,
                   other=first(b,c),revision=revision,proof=proof,cpu=proof["cpu"] if proof else 0.)
        if "prior" in records:
            row["prior_first"] = first(records["prior"],b)
        end = min(map(stop,records.values()))
        for k,r in records.items():
            row[k] = reconstruct(slot,r,k,p,state,law,fit,end,play,sim)
        return row


def stats(rows,role):
    def pick(r):
        return r[role] if role in (*ROLES,"prior") else r[r["choice"][role]]
    chosen = [pick(r) for r in rows]
    n = np.array([x["n"] for x in chosen])
    tail = [x["motion"]["tail"] for x,r in zip(chosen,rows,strict=True)
            if all(r[k]["motion"] and r[k]["motion"]["tail_frames"]==15 for k in ROLES)]
    comparisons = {}
    for k in ROLES[:2]:
        d = n-np.array([r[k]["n"] for r in rows])
        groups = {}
        for r,v in zip(rows,d,strict=True):
            key = r["panel"]+str(r["i"]//study.PANELS[r["panel"]][1])
            groups[key] = groups.get(key,0)+v
        comparisons[k] = dict(groups=groups,gained=sum(d.clip(min=0)),lost=sum(-d.clip(max=0)),
                              omit=d.sum()-max(groups.values()),openings_lost=sum((n==0)&(d<0)))
    return dict(**{k:sum(x[k] for x in chosen) for k in ("n","floor","high","strong","rises")},
                scores=n,reach=(n[:,None]>=np.arange(1,9)).sum(0),median=np.median(n),
                comparisons=comparisons,tail=[len(tail),np.mean(tail) if tail else None],
                matched=verifier.continuity(chosen,"matched"),motion=verifier.continuity(chosen,"motion"))


def main():
    files = [*study.inputs(),Path(__file__),*(Path(m.__file__) for m in (
        old,verifier,verifier.quality,sessions.base.checkup,governor.verify,pair.common,pair.fit))]
    fit,law = governor.screen.weights(),study.weights()
    constants = old.archive.sim.constants()
    rows,holds = [],[]
    with pair.runtime() as (play,sim):
        for name,i in study.visits():
            r = one(name,i,law,fit,constants,files,play,sim)
            (rows if study.mode(name,i)=="active" else holds).append(r)
            print(name,i,pair.cpu(),flush=True)
    assert len(rows)==96 and len(holds)==4
    reports = {}
    for name in (*study.PANELS,"all"):
        subset = [r for r in rows if r["panel"]==name or name=="all"]
        roles = (*ROLES,"prior") if name=="original" else ROLES
        reports[name] = {k:stats(subset,k) for k in roles}
    sessions.base.write(RESULT,dict(rows=rows,holds=holds,stats=reports,cpu=pair.cpu(),
                                   generation=sum(r["cpu"] for r in rows+holds),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
