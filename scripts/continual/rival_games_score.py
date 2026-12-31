"""CL1970. Regenerate every action, count every launch and attribute series losses."""
import json
from pathlib import Path
import sys
import numpy as np
from . import rival_games_native as job, rival_games_recover as retry, rival_games_witness as repeat
from . import fresh_effort_score as earlier_score
from .rival_games_native import ROOT,earlier,read,pins,cpu,audit,controller
from .fresh_effort_score import calibrate,stats

OUT = ROOT/"summary.json"


def records(g):
    """Map the action that follows each preparation to its own incoming shot."""
    offset = 0
    turns = {a["t"]:a for a in g.get("trials",[])}
    for p in g["points"]:
        req = [r for r in g["requests"] if offset<=r["tick"]<offset+len(p["obs"])]
        for j,(m,r) in enumerate(zip(p["placements"]["delivered"],req,strict=True)):
            choice = turns.get(req[j-1]["recovery"]+8,{}) if j else {}
            key = choice.get("branch","wait" if j else "opening")
            if "branch" in choice:
                assert choice["cue"]==r["tick"]
            yield dict(branch=key,leg=j,point=p["point_index"],tick=r["tick"],
                       hit=m["near_contact"] is not None,legal=bool(m["near_landed"]),
                       revision=r["revision"]["changed"],f=r["choice"]["f"],guess=choice.get("guess"))
        offset += len(p["obs"])


def summary(games):
    s=stats.statistics(games)
    checks=[audit.judge(g) for g in games]
    angles = [list(records(g)) for g in games]
    legs = [t for a in angles for t in a]
    s["above_two"] = sum(g["returns"]>2 for g in games)
    s["above_ten"] = sum(g["returns"]>10 for g in games)
    s["replies"] = s["later"][0]/s["total"]
    s["fallback"] = sum(x["fallback"] for x in checks)
    s["motion"] = audit.motion(games)
    for name,v in s["motion"].items():
        v["absolute"] = v["jerk"]*v["rms"]
    s["branches"] = {}
    for name in sorted({t["branch"] for t in legs}):
        shots = [t for t in legs if t["branch"]==name]
        s["branches"][name] = dict(n=len(shots),hit=sum(t["hit"] for t in shots),
                        legal=sum(t["legal"] for t in shots),revision=sum(t["revision"] for t in shots))
    assert sum(d["legal"] for d in s["branches"].values())==s["total"]
    s["optical"] = calibrate.audit(games,"carry",None,0)
    s["terminal"] = [a[-1] for a in angles]
    return s


def first(g,h):
    offset=0
    for k,(p,q) in enumerate(zip(g["points"],h["points"])):
        assert all(p[x]==q[x] for x in ("card","shot","opening_count"))
        t=next((t for t,(u,v) in enumerate(zip(p["actions"],q["actions"])) if u!=v),None)
        if t is None:
            assert all(p[x]==q[x] for x in ("events","actions","obs","placements"))
            offset+=len(p["obs"])
            continue
        assert p["obs"][:t+1]==q["obs"][:t+1]
        trial = next((a for a in g["trials"] if a["t"]==offset+t and a["side"]),None)
        # A change during the previous flight is matched to the next delivered leg.
        if trial:
            leg = len([a for a in g["requests"] if offset<=a["tick"]<=offset+t])
        else:
            leg = len([a for a in g["requests"] if offset<=a["tick"]<=offset+t])-1
        assert leg>=0
        delivered = [x["placements"]["delivered"] for x in (p,q)]
        if any(len(d)<=leg for d in delivered):
            return dict(point=k,t=t,early=bool(trial),leg=leg,paired=False)
        a,b=[d[leg] for d in delivered]
        if a["far_contact"]!=b["far_contact"] or a["near_bounce"]!=b["near_bounce"]:
            changed = {event:{field:float(np.abs(np.subtract(a[event][field],b[event][field])).max())
                              for field in ("ball","velocity","spin","time")}
                       for event in ("far_contact","near_bounce")}
            return dict(point=k,t=t,early=bool(trial),leg=leg,paired=False,difference=changed)
        return dict(point=k,t=t,early=bool(trial),leg=leg,paired=True,
                    branch=trial.get("branch") if trial else "optical",
                    saved=int(a["near_landed"])-int(b["near_landed"]))
    assert len(g["points"])==len(h["points"]) and g["returns"]==h["returns"]
    return None


def compare(early,baseline):
    rows = [dict(i=i,delta=g["returns"]-h["returns"],change=first(g,h))
            for i,(g,h) in enumerate(zip(early,baseline,strict=True))]
    delta = [r["delta"] for r in rows]
    changes = [r["change"] for r in rows if r["change"]]
    return dict(rows=rows,net=sum(delta),trim=sum(delta)-max(0,max(delta)),
                longer=sum(a>0 for a in delta),shorter=sum(a<0 for a in delta),
                saved=sum(d.get("saved")==1 for d in changes),
                lost=sum(d.get("saved")==-1 for d in changes),
                timing=sum(d["early"] for d in changes),optical=sum(not d["early"] for d in changes))


def report():
    sys.setrecursionlimit(7000)
    from . import intercept_games as study
    t0 = cpu()
    deck,old,locked = earlier.roster()
    files=set(map(Path,locked))
    models=job.models(files)
    inputs=pins(files)
    archive = json.loads(repeat.OUT.read_bytes())
    assert all(earlier.digest(k)==v for k,v in archive["pins"].items())
    extras = [Path(a.__file__) for a in (job,retry,repeat,earlier_score,calibrate,stats,stats.audit,
              stats.audit.audit,stats.audit.timing,retry.credit_cue,retry.cam,retry.packet_revision,audit)]
    files.update([Path(__file__),repeat.OUT,ROOT/"PROJECTION.md",*extras])
    games,baseline = [],[]
    per_game = []
    with study.context(),retry.supported() as absent:
        a,b = (earlier.player("original",old) for _ in range(2))
        for i,card in enumerate(deck["assessment"]):
            path = ROOT/f"early-{i}.json.gz"
            files.update((path,earlier.path("original",i)))
            d = read(path)
            assert d["i"]==i and d["pins"]==inputs
            g = d["game"]
            assert g["points"][0]["card"]==card
            assert d["before"]==earlier.state(a,"original")
            check=controller.Controller(a,models)
            check.begin((-1,1)[i%2])
            j=len(absent)
            job.issue(check,g)
            per_game.append(len(absent)-j)
            assert d["after"]==earlier.state(a,"original")
            b.begin((-1,1)[i%2])
            earlier.resume(b,"original",i,d["ready"],locked)
            assert len(absent)==j+per_game[-1]
            baseline.append(read(earlier.path("original",i))["game"])
            games.append(g)
            mark=archive["rows"][i]
            assert mark["score"]==g["returns"] and mark["i"]==i
            repeat.check.check_points(g,mark["points"])
    with retry.supported():
        data={name:summary(g) for name,g in (("original",baseline),("early",games))}
    costs=np.vstack([g["overhead"] for g in games])
    pair = compare(games,baseline)
    timers = [read(ROOT/f"early-{i}.json.gz")["cpu"] for i in range(24)]
    return dict(data=data,pair=pair,abstention=per_game,absent=absent,
                capture=len(costs),capture_ms=(1000*np.percentile(costs,[50,95,100],axis=0)).tolist(),
                run_cpu=sum([timers[-1]]+[x for x,y in zip(timers,timers[1:]) if y<x]),
                verified_cpu=archive["cpu"],cpu=cpu()-t0,pins=pins(files))


if __name__=="__main__":
    data = report()
    with OUT.open("x") as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write("\n")
    for k,r in data["data"].items():
        print(k,r["median"],r["total"],r["branches"],r["changes"],r["motion"]["measured"])
    print({k:v for k,v in data["pair"].items() if k!="rows"},data["capture_ms"])
