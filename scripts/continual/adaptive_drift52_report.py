"""CL2052. Transfer screen and complete matched public replay from saved histories."""
from collections import Counter
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import adaptive_drift52_transfer as play, pitch_field_report as grade
from .adaptive_drift52_transfer import ROOT,bank,fit,policy,live,delivery,BODIES,ROLES,T

CLOCK = live.s.stream


def cases(data,key):
    return [dict(data["rows"][h["row"]],**h) for g in data["histories"][key] for h in g]


def training():
    summary = {}
    for name in bank.PARTS:
        rows = bank.load(name)
        source = [np.load(p) for _,p in bank.paths(name)]
        flags = np.concatenate([f["flags"] for f in source],axis=0)
        summary[name] = dict(initial=len(flags),coverage=flags.sum(0).tolist(),later=len(rows.start),
             armed=int((rows.start<bank.TICKS).sum()),cpu=sum(float(f["cpu"]) for f in source))
        for f in source:
            f.close()
    with np.load(fit.WEIGHTS) as f:
        summary["fit"] = dict(cpu=float(f["cpu"]),events=int(f["draws"].size)*(fit.POPULATION+2))
    with np.load(ROOT/"screen.npz") as f:
        summary["held"] = dict(cpu=float(f["cpu"]))
        for k in ("ordinary","learned","reversed"):
            x = f[k]
            summary["held"][k] = {name:[int((x[:,col]>=n).sum()) for n in grade.REACH]
                                  for col,name in ((1,"combined"),(2,"combined50"))}
    return summary


def permits():
    counts = np.zeros(3)
    for body in BODIES:
        data = delivery.read(play.path(body))
        for role,sign in (("learned",1),("ordinary",-1)):
            counts += sign*np.array([sum(r["combined"]>=n for r in cases(data,role)) for n in (1,2,3)])
    a,b,c = counts
    x = training()["held"]
    return bool((a>=-8 and (b>=2 or c>=1)) or
                x["learned"]["combined"][1]>=5+max(x[k]["combined"][1] for k in ("ordinary","reversed")))


def reissue(r,actor,params,context):
    player = bank.session(actor,params,context)
    recorder = policy.Trace()
    home = np.asarray(r["log"][0][2])
    moves = []
    assert len(r["log"])==live.s.STEPS
    for k,(t,q,ref,blade,packet,enabled,ended,reason) in enumerate(r["log"]):
        if k:
            assert tuple(ref)==last.issued
        frames = tuple(CLOCK.Frame(**m) for m in packet)
        for f in frames:
            assert f.stamp<=f.processed<=t
            if f.wrist is not None:
                assert f.wrist_stamp<=f.wrist_processed<=t
        observed = CLOCK.Observation(t,None,tuple(q),tuple(ref),tuple(home),None,blade,frames,False,False,True)
        req,last = live.s.issue(player,observed)
        assert (req.enabled,req.ended,req.reason)==(enabled,ended,reason)
        recorder.observe(observed,req,last)
        moves.append(np.rint((last.issued-home)/live.s.session.TICK))
    np.testing.assert_array_equal(moves,r["command"])
    pitch = np.asarray([v[1][1:4] for v in r["log"]])
    expected = np.rint(np.asarray(r["observed_pitch"])[:len(pitch)])
    np.testing.assert_array_equal(pitch,home[1:4]+expected*live.s.session.TICK)
    reading = recorder.reading()
    assert json.loads(json.dumps(live.records.bank.pack(reading)))==r["reading"]
    assert json.loads(json.dumps(recorder.evidence(reading)))==r["record"]
    live.replay.verify(r)
    return reading


def replay(data):
    params = np.load(fit.WEIGHTS)["params"]
    history = data["histories"]
    n = len(history["ordinary"])
    actors = [{k:play.Player(k) for k in ROLES} for _ in range(n)]
    records = data["rows"]
    checked = set()
    for j in range(T):
        for key in ROLES:
            assignment = [h[j] for h in history[key]]
            evidence = [records[h["row"]]["record"] for h in assignment]
            shift = play.assign(evidence) if key=="shuffled" else {}
            for i,h in enumerate(assignment):
                agent = actors[i][key]
                row = records[h["row"]]
                assert (i,j)==(row["i"],row["j"])
                assert h["source"]==shift.get(i) and agent.state()==h["before"]
                assert agent.signal().tolist()==h["signal"]
                if j==0:
                    assert not any(h["signal"]) and h["row"]==history["ordinary"][i][j]["row"]
                reading = reissue(row,agent.base,params,agent.signal())
                checked.add(h["row"])
                item = evidence[i]
                if i in shift:
                    item = dict(item,drift=evidence[shift[i]]["drift"])
                agent.update(reading,item)
                assert h["after"]==agent.state()
    assert len(checked)==len(records)
    return n*len(ROLES)*T*live.s.STEPS


def summarize(rows):
    out = grade.grade(rows,True)
    out["small"] = [sum(r["small"]>=n for r in rows) for n in grade.REACH]
    out["trace"] = sum(r["record"] is not None for r in rows)
    out["uses"] = sum(bool(r["signal"][0]) for r in rows)
    out["permuted"] = sum(r["source"] is not None for r in rows)
    out["drift"] = (np.quantile([r["signal"][1] for r in rows if r["signal"][0]],[.1,.5,.9]).tolist()
                    if out["uses"] else None)
    return out


def compare(a,b):
    stats = {}
    for key in ("power","combined","combined50"):
        x,y = (np.array([r[key] for r in rows]) for rows in (a,b))
        d = ((x>=2).astype(int)-(y>=2)).reshape(-1,T).sum(1)
        stats[key] = dict(gains=[int(((x>=n)&(y<n)).sum()) for n in grade.REACH],
                          losses=[int(((x<n)&(y>=n)).sum()) for n in grade.REACH],
                          net=int(d.sum()),omitted=int(d.sum()-d.max(initial=0)),rooms=d.tolist())
    changed,matched,simultaneous = [],[],[]
    for x,y in zip(a,b,strict=True):
        assert (x["i"],x["j"],x["start"])==(y["i"],y["j"],y["start"])
        d = grade.score.divergence(x,y)
        if d is not None:
            assert x["log"][d][:5]==y["log"][d][:5]
            q = next((k for k,(u,v) in enumerate(zip(x["log"],y["log"],strict=True)) if u[1]!=v[1]),None)
            at = y["hits"][1][3] if len(y["hits"])>1 else 0.
            changed.append([d,d/30.<at,q is not None,q is not None and q/30.<at])
        if "early" in x and "early" in y and y["early"][0]>0. and abs(x["early"][0]/y["early"][0]-1.)<=.10:
            matched.append([x["early"],y["early"]])
        if min(len(x["clearance"]),len(y["clearance"]))>=2:
            simultaneous.append([[r["hits"][1][0]*1000.,r["hits"][1][2]*1000.,r["clearance"][1][1]*1000.]
                                 for r in (x,y)])
    stats["movement"] = dict(changed=len(changed),before=sum(r[1] for r in changed),
        rounded=sum(r[2] for r in changed),rounded_before=sum(r[3] for r in changed),
        matched=len(matched),similar_speed=grade.average(matched),
        common=len(simultaneous),second=grade.average(simultaneous))
    return stats


def panel(body):
    t = process_time()
    data = delivery.read(play.path(body))
    verified = replay(data)
    rows = {k:cases(data,k) for k in ROLES}
    phases = {}
    for name,visits in dict(all=range(T),initial=[0],second=[1],early=range(1,4),
                            later=range(1,T),last=range(4,T)).items():
        phases[name] = {k:summarize([r for r in rows[k] if r["j"] in visits]) for k in ROLES}
    contrast = {k:compare(rows["learned"],v) for k,v in rows.items() if k!="learned"}
    passed = {}
    for k,d in contrast.items():
        x,y = phases["all"]["learned"],phases["all"][k]
        passed[k] = dict(robust=d["combined"]["omitted"]>0,
                openings=x["combined"][1]>=y["combined"][1],triples=x["combined"][3]>=y["combined"][3],
                stricter=x["combined50"][2]>=y["combined50"][2],
                turns=x["measured"][3]<=1.05*y["measured"][3],
                jerk=x["measured"][2]<=1.05*y["measured"][2],coast=x["coast"]<=1.05*y["coast"])
    output = dict(phases=phases,comparison=contrast,checks=passed,verified=verified,distinct=len(data["rows"]),
                  cpu=data["cpu"],report=process_time()-t)
    with (ROOT/f"review-{body}.json").open("x") as f:
        json.dump(output,f,allow_nan=False,indent=2)
        f.write("\n")
    for key,v in phases["all"].items():
        print(body,key,v["combined"],v["combined50"],v["trace"],v["uses"],flush=True)


def combine():
    allowed = permits()
    panels = (*BODIES,"fresh") if allowed else BODIES
    metrics = {b:json.loads((ROOT/f"review-{b}.json").read_text()) for b in panels}
    practice = training()
    total = sum(t["cpu"] for t in practice.values())+sum(m["cpu"]+m["report"] for m in metrics.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(study="CL2052",practice=practice,panels=metrics,fresh=allowed,cpu=total),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    for k in sys.argv[1:]:
        if k=="summary":
            combine()
        elif k=="check":
            print(permits())
        else:
            panel(k)
