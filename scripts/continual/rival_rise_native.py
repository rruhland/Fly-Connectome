"""CL1984. Evaluate public options on matched arrivals before a movement is chosen."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np

from . import rival_rise as model, rival_rise_capture as capture
from . import rival_lattice_transfer as prior
from .rival_rise_capture import ROOT,PLAN
from .rival_lattice_transfer import study,history

engine=study.engine
RULE=ROOT/"PILOT.md"
PILOT=ROOT/"pilot.json.gz"
ROLES=[("early","keep",0.),("spread","keep",0.),("local","keep",0.),("common","keep",0.)]
ROLES+=[("local",name,g) for name in ("renew","reset","merge","delay") for g in (1.,.5)]


def cases(panel,advance,files):
    if panel in (909,914):
        path=study.damper.PRACTICE if panel==909 else study.damper.ROOT/"transfer.json.gz"
        files.add(path)
        rows={(r["uid"],r["j"]):r for r in history.read(path)["rows"]}
        for m,early,s,prior_row,p in history.cases(panel,files):
            row=rows.pop((m["uid"],m["j"]),None)
            if not row:
                continue
            action=row["moves"]["hard"]
            kind=action["kind"]
            if kind not in ("wide","low"):
                continue
            state,reason,q=advance(early,s,np.array(action["prefix"]))
            assert not reason
            np.testing.assert_array_equal(q,action["history"])
            yield (m["i"],0,m["j"]),state,kind,np.array(m["f"]),np.array(action["ref"]),p,m["cue"],action
        assert not rows
    elif panel in (1970,1979):
        iterator=study.capture.cases(files) if panel==1970 else capture.cases(0,files)
        for early,s,p,t,m,h in iterator:
            kind=m["trial"].get("branch")
            if kind not in ("wide","low"):
                continue
            key=(m["i"],p["point_index"],m["j"])
            yield key,s,kind,np.array(m["r"]["choice"]["f"]),np.array(h["ref"]),p,t,dict(bound=m["r"].get("recovery",m["r"]["tick"]+46)-m["r"]["tick"])
    else:
        raise ValueError(panel)


def material(files):
    files.update({prior.OUT,prior.BANK,*[Path(m.__file__) for m in
      (model,model.front,model.lattice,model.stroke_phase,model.stroke_phase.previous,
       model.stroke_phase.previous.arrival_clock,prior,prior.fit,study,history,capture,engine,study.capture)]})
    return history.model(files),study.model(files),dict(np.load(prior.BANK))


def trial(row,actors,limits,evaluate,roles,exclude,expanded):
    key,s,kind,f,start,p,t,action=row
    low,wide,base=actors
    reader=model.Readout(low,wide,prior.fit.Readout(base,key[0] if exclude else None))
    q=np.array([s["prev"][:5],s["q"][:5]])
    packet=[z[1] for z in p["obs"][t:t+38]]
    seen=model.stroke_phase.renewed(packet)
    old={};replay={};tapes=[]
    for version,method,g in roles:
        if version not in old:
            u,z=model.cue(reader,kind,f,start,q,limits,version)
            old[version]=u
            replay[version],=evaluate(s,[u])
        u=old[version]
        if seen is not None and method!="keep":
            k=seen[0]
            if k<len(replay[version]["q"]):
                enc=np.array(replay[version]["q"][k])
                ref=np.clip(start+limits[0]*u[:k].sum(0),*limits[1:])
                u=model.update(reader,kind,f,start,q,limits,version,u,(method,g),seen,ref,enc)
                np.testing.assert_array_equal(u[:k],old[version][:k])
        tapes.append(u)
    if "bound" not in action:
        np.testing.assert_array_equal(action["tape"],tapes[0])
        assert replay["early"]["grades"][0]==action["actual"]["grades"][0]
    else:
        prior_motion=replay["spread" if expanded else "early"]
        role=old["spread" if expanded else "early"]
        n=min(46,len(prior_motion["q"]),len(p["actions"])-t,action["bound"])
        recorded=np.asarray(p["actions"][t:t+n])[:,:5]
        events=p["placements"]["delivered"][key[2]]
        assert prior_motion["grades"][0]["win"]==bool(events["near_landed"])
        assert prior_motion["grades"][0]["hit"]==bool(events["near_contact"])
        # The executed tape ends as soon as a new recovery is detected.
        np.testing.assert_array_equal(recorded,role[:n])
        np.testing.assert_allclose(prior_motion["q"][:n],[v[2] for v in p["obs"][t:t+n]],atol=1.e-7,rtol=0.)
    codes,keep,inv=np.unique(np.asarray(tapes).reshape(len(roles),-1),axis=0,
                             return_inverse=True,return_index=True)
    records=evaluate(s,[tapes[i] for i in keep],(0.,-1.,1.))
    answers=[study.envelope(records[i]) for i in inv]
    return dict(key=key,kind=kind,f=f.tolist(),start=start.tolist(),initial=q.tolist(),
                update=(None if seen is None else (seen[0],seen[1].tolist())),
                unique=keep.tolist(),map=inv.tolist(),answers=answers,
                commands=[tapes[i].tolist() for i in keep],q=[r["q"] for r in records])


def run(panels,roles,out,extra=()):
    sys.setrecursionlimit(6800)
    t=process_time()
    files={PLAN,RULE,Path(__file__),*extra}
    actors=material(files)
    results={}
    with engine.court(files) as (limits,advance,evaluate):
        for panel in panels:
            rows=results[panel]=[]
            for record in cases(panel,advance,files):
                rows.append(trial(record,actors,limits,evaluate,roles,panel==909,panel==1979))
                if len(rows)%10==1:
                    print(panel,len(rows),round(process_time()-t,2),flush=True)
            y=np.array([[x["win"] for x in row["answers"]] for row in rows])
            print(panel,len(rows),y[:,:,0].sum(0),y.all(2).sum(0),flush=True)
    study.save(out,dict(roles=roles,panels=results,cpu=process_time()-t,pins=history.pins(files)))


if __name__=="__main__":
    run((909,914,1970),ROLES,PILOT)
