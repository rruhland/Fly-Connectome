"""CL1995. Reissue public movement variants from the same archived arm and arrival."""
from pathlib import Path
from contextlib import contextmanager
import os
from time import process_time
import sys
import numpy as np

from . import rival_random_witness as witness, rival_settle as history
from . import rival_symmetry_select as choose, rival_symmetry_archive as archive
from .rival_symmetry_archive import ROOT,PLAN
from . import rally_handover_pilot as pilot
from .rally_handover_pilot import prior, source, env, store, pins

FORECAST=ROOT/"forecasts.json.gz"
PLAN2=ROOT/"MOTION.md"
MODES=("settle","lateral","full","fixed","wide")


@contextmanager
def native(files):
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt29_partner_fast as native
    from . import recovery_clock as clock, body_start, braking_credit as job, late_meeting_drive as replay
    core,=os.sched_getaffinity(0)
    assert pins([env.PLAN])[str(env.PLAN)] == env.LOCK
    stocks = clock, body_start, job, replay, t, long
    files.update([env.PLAN, Path(__file__), Path(native.__file__).with_suffix('.cpp'), long.C.L.F.CPP,
                  Path(store.__code__.co_filename), Path(prior.checked.__code__.co_filename),
                  Path(env.read.__code__.co_filename), Path(env.source.__file__),Path(env.__file__),Path(job.engine.access.__file__)])
    files.update(Path(m.__file__) for m in (*stocks, job.fork, job.engine, job.engine.access, t.A, long.C,
                                              long.C.B, long.C.L.F, long.P.cache, long.P.E, replay.model))
    a, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            yield env.Arena(a, hand, sim, guard, stocks)
    finally:
        a.close()
        stock.close()



def cases(role,files):
    assert role in ("original","high","settle")
    data=archive.read(FORECAST,files)
    assert pins(data["pins"])==data["pins"]
    hints={tuple(r["index"]):r for r in data["data"][role]["rows"]}
    stream=history.cases(files) if role=="settle" else witness.cases(role,files)
    for (_,begin,cut),p,t,m,_ in stream:
        if not m["j"]:
            continue
        i,k,j=m["i"],m["p"],m["j"]
        hint=hints.pop((i,k,j))
        assert hint["label"]==m["r"]["choice"]["f"]
        np.testing.assert_allclose(hint["forecast"]["original"],m["trial"]["guess"],atol=1.e-9,rtol=0.)
        yield begin,cut,p,t,m,hint
    assert not hints


def get_turn(library,ready,initial,previous,limits,hint):
    return choose.live.Turn(library,ready,initial,previous,limits,hint,"settle")


def check_start(p,meta,t):
    req=meta["r"]
    n=min(46,len(p["obs"])-t,req.get("recovery",req["tick"]+46)-req["tick"])
    if hit:=p["placements"]["delivered"][meta["j"]]["near_contact"]:
        n=min(n,hit["step"]-t)
    return n


def evaluate(court,example,models,library,versions=MODES):
    begin,cut,p,t,m,hint=example
    at=m["start"]
    prior_hint=m["trial"]["guess"]
    f=np.asarray(hint["label"])
    ready=models.home
    ordinary=prior.replay(models.archive,f,m["r"]["revision"],ready,court.limits)
    before=np.array(p["actions"][at:t])[:,:5]
    first=p["obs"][at][3]
    prev=p["actions"][at-1][:5]
    groups={}
    samples={}
    # Always evaluate the actions that actually occurred, including retries.
    # For a recorded active drive, keep the tape through its hit or its new recovery.
    n=check_start(p,m,t)
    assert n>0
    tape=np.zeros((46,5))
    tape[:n]=np.array(p["actions"][t:t+n])[:,:5]
    groups[before.tobytes()]={"actual":env.fixed(tape)}
    prefixes={"actual":before}
    labels={}
    turns={}
    for name in versions:
        fresh=hint["forecast"]["frozen" if name=="fixed" else "online"]
        guess=choose.select(prior_hint,fresh,name)
        a=get_turn(library,ready,first,prev,court.limits,guess)
        assert choose.idle(guess)==a.idle
        if a.idle:
            assert "branch" not in m["trial"]
            commands=before
        else:
            commands=np.array([a.prepare(u[0],u[1]) for u in p["obs"][at:t]])
        branch=a.cue(f)
        turns[name]=a
        labels[name]=branch
        prefixes[name]=commands
        groups.setdefault(commands.tobytes(),{})[name]=pilot.Issue(a,p["obs"][t:t+46],ordinary)
    for team in groups.values():
        u=prefixes[next(iter(team))]
        s,reason,positions=court.advance(begin,cut,u)
        if "actual" in team:
            assert not reason
            np.testing.assert_allclose(positions,[o[2][:5] for o in p["obs"][at:t+1]],atol=1.e-7,rtol=0.)
        if reason:
            for name in team:
                samples[name]=dict(fault=reason,grades=[],tape=u.tolist())
            continue
        for name in team:
            if name=="actual":
                continue
            a=turns[name]
            np.testing.assert_allclose(s["ref"][:5],ready if a.idle else a.ref,atol=1.e-8,rtol=0.)
        for name,r in court.run(s,team).items():
            approach=r["grades"][0]
            command=np.array(r["tape"])
            if name=="actual":
                assert approach["win"]==hint["legal"],(hint["index"],approach,hint["legal"])
                assert approach["hit"]==(p["placements"]["delivered"][m["j"]]["near_contact"] is not None)
            if name=="settle" and m["role"]=="settle":
                assert approach["win"]==hint["legal"]
                # A local fork can terminate earlier than a native game on a miss.
                # Check each command it consumed and reissue any remaining public
                # requests up to the comparison boundary from the same controller.
                steps=min(len(r["q"]),n)
                np.testing.assert_allclose(command[:steps],tape[:steps],atol=1.e-8,rtol=0.)
                if steps<n:
                    assert not approach["hit"] and not np.any(command[steps:])
                    for k in range(steps,n):
                        _,_,q0,ref0=p["obs"][t+k]
                        u0=team[name](k,np.array(q0)[:5],np.array(ref0)[:5])
                        np.testing.assert_allclose(u0,tape[k],atol=1.e-8,rtol=0.)
                np.testing.assert_allclose(u,before,atol=1.e-8,rtol=0.)
            if name!="actual":
                a=turns[name]
                if a.revised is not None and approach["hit"]:
                    assert a.revised<approach["approach"][0]*60.
            samples[name]=dict(fault=None,reads=len(r["q"]),grades=r["grades"],tape=np.vstack([u,command]).tolist())
    return dict(index=hint["index"],label=labels,n=n,horizon=len(before),result=samples)


def run(role):
    sys.setrecursionlimit(7800)
    files={PLAN,PLAN2,Path(__file__),*[Path(q.__file__) for q in (choose,choose.live,
        choose.live.settle,choose.live.settle.release,archive,pilot,source,prior,history,witness)]}
    models=pilot.Models(files)
    from scripts.experimental import tt1065_rotary_transfer as optical
    files.update([Path(optical.__file__),optical.MODEL])
    normal=optical.Arm().coef[-2:,1].copy()
    library=choose.live.Library(**vars(models.model(None)),normal=normal,variant="settle")
    result=[]
    inputs=cases(role,files)
    with native(files) as court:
        for example in inputs:
            example[4]["role"]=role
            row=evaluate(court,example,models,library)
            result.append(row)
            if len(result)%20==0 or not row["result"]["actual"]["grades"][0]["win"]:
                print(role,len(result),row["index"],[int(bool(v["grades"]) and v["grades"][0]["win"])
                      for v in row["result"].values()],round(process_time(),1),flush=True)
        store(ROOT/f"motion-{role}.json.gz",files,rows=result,checks=court.checks)


if __name__=="__main__":
    run(sys.argv[1])
