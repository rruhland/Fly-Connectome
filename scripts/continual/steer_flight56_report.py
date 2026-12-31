"""CL2056. Verify all public actions and history transfers before comparing progress."""
from time import process_time
import json
import sys
import numpy as np

from . import adaptive_drift52_report as earlier, steer_flight56_transfer as play
from .steer_flight56_transfer import live,policy,delivery,bank,fit,T,ROLES,BODIES,ROOT

clock = live.s.stream


def reissue(row,actor):
    model = actor.session()
    trace = policy.Trace()
    initial = np.array(row["log"][0][2])
    issued = []
    assert len(row["log"])==live.s.STEPS
    for j,(time,q,ref,blade,frames,on,ended,reason) in enumerate(row["log"]):
        if j:
            assert tuple(ref)==last.issued
        batch = tuple(clock.Frame(**f) for f in frames)
        for f in batch:
            assert f.stamp<=f.processed<=time
            if f.wrist is not None:
                assert f.wrist_stamp<=f.wrist_processed<=time
        obs = clock.Observation(time,None,tuple(q),tuple(ref),tuple(initial),None,blade,batch,False,False,True)
        req,last = live.s.issue(model,obs)
        assert (req.enabled,req.ended,req.reason)==(on,ended,reason)
        trace.observe(obs,req,last)
        issued.append(np.rint((last.issued-initial)/live.s.session.TICK))
    np.testing.assert_array_equal(issued,row["command"])
    measured = np.rint(row["observed_pitch"][:len(issued)])
    np.testing.assert_array_equal([v[1][1:4] for v in row["log"]],
                                  initial[1:4]+measured*live.s.session.TICK)
    reading = trace.reading()
    assert json.loads(json.dumps(trace.evidence(reading)))==row["record"]
    assert json.loads(json.dumps(live.records.bank.pack(reading)))==row["reading"]
    live.replay.verify(row)
    return reading


def check(data):
    params = fit.models()
    hist = data["histories"]
    rows = data["rows"]
    n = len(hist["learned"])
    covered = set()
    for key in ROLES:
        actors = [play.Actor(key,params) for _ in range(n)]
        for j in range(T):
            observed = [rows[h[j]["row"]]["record"] for h in hist[key]]
            for i,actor in enumerate(actors):
                item = hist[key][i][j]
                row = rows[item["row"]]
                covered.add(item["row"])
                assert (row["i"],row["j"])==(i,j)
                assert item["before"]==actor.save() and item["signal"]==actor.signal()
                if j==0:
                    assert item["signal"]==0.
                    if key in ROLES[2:]:
                        assert item["row"]==hist["learned"][i][0]["row"]
                reading = reissue(row,actor)
                update,source = play.assignment(key,i,observed)
                assert source==item["source"]
                actor.update(reading,update)
                assert item["after"]==actor.save()
    assert len(covered)==len(rows)
    return len(ROLES)*n*T*live.s.STEPS


def compare(rows,reference,paired):
    # The earlier utility groups by blocks of eight. Recompute all setting
    # counts explicitly for later-only panels and matched pairs of installations.
    assert len(rows)%8==0
    result = earlier.compare(rows,reference)
    for k in ("power","combined","combined50"):
        groups = [0]*(1+max(r["i"] for r in rows)//(2 if paired else 1))
        for x,y in zip(rows,reference,strict=True):
            index = x["i"]//(2 if paired else 1)
            groups[index] += int(x[k]>=2)-int(y[k]>=2)
        assert sum(groups)==result[k]["net"]
        result[k].update(rooms=groups,omitted=sum(groups)-max(0,max(groups)))
    changed = []
    for a,b in zip(rows,reference,strict=True):
        if len(a["clearance"])>1 and len(b["clearance"])>1:
            changed.append((a["hits"][1][2]-b["hits"][1][2])*1000.)
    result["movement"]["radius_delta_mm"] = (np.quantile(changed,[.1,.5,.9]).tolist() if changed else None)
    return result


def grade(rows):
    return dict(earlier.grade.grade(rows,True),
                usable=sum(r["record"] is not None for r in rows),
                positive=sum(r["signal"]>0 for r in rows),negative=sum(r["signal"]<0 for r in rows),
                exchanged=sum(r["source"] is not None for r in rows))


def inspect(body):
    t = process_time()
    data = delivery.read(play.path(body))
    assert data["body"]==body
    verified = check(data)
    histories = {k:earlier.cases(data,k) for k in ROLES}
    stages = {}
    changes = {}
    for name,visits in dict(all=range(T),first=[0],second=[1],later=range(1,T),last=range(4,T)).items():
        rows = {k:[r for r in v if r["j"] in visits] for k,v in histories.items()}
        stages[name] = {k:grade(v) for k,v in rows.items()}
        if name in ("all","later"):
            changes[name] = {k:compare(rows["learned"],v,body=="fresh") for k,v in rows.items() if k!="learned"}
    for key,a in stages["later"].items():
        print(body,key,a["n"],a["combined"],a["combined50"],a["positive"],a["negative"],flush=True)
    checks = {}
    for key,x in changes["later"].items():
        d = stages["later"]
        a,b = d["learned"],d[key]
        checks[key] = dict(robust=x["combined"]["omitted"]>0,openings=a["combined"][1]>=b["combined"][1],
                   triples=a["combined"][3]>=b["combined"][3],strict=a["combined50"][2]>=b["combined50"][2],
                   turns=a["measured"][3]<=1.05*b["measured"][3],jerk=a["measured"][2]<=1.05*b["measured"][2],
                   coast=a["coast"]<=1.05*b["coast"])
    with (ROOT/f"report-{body}.json").open("x") as f:
        json.dump(dict(body=body,stages=stages,comparison=changes,verified=verified,distinct=len(data["rows"]),
                       checks=checks,active_cpu=data["cpu"],audit_cpu=process_time()-t),f,indent=2,allow_nan=False)
        f.write("\n")


def training():
    stats = {}
    cost = 0.
    for name in ("pilot","practice","screen"):
        data = play.setups.load(name)
        z = data.context[::play.setups.COUNT,1].reshape(-1,2)
        cost += sum(float(np.load(p)["cpu"]) for _,p in play.setups.paths(name))
        stats[name] = dict(initial=z.size,usable=int((z!=0).sum()),
            opposite=int((z.prod(axis=1)<0.).sum()),later=len(data.start),armed=int((data.start<bank.TICKS).sum()))
    for p in (ROOT/"pilot.npz",ROOT/"screen.npz",*(fit.weights(k) for k in fit.ROLES)):
        with np.load(p,allow_pickle=False) as f:
            cost += float(f["cpu"])
    with np.load(ROOT/"screen.npz",allow_pickle=False) as f:
        stats["screen"]["comparisons"] = {k:dict(series=[int((f[k][:,1]>=j).sum()) for j in (1,2,3,4)],
             strict=[int((f[k][:,2]>=j).sum()) for j in (1,2,3,4)],
             margins=f[k][:,[8,9,12,13]].mean(0).tolist()) for k in f.files if k!="cpu"}
    return dict(stats,cpu=cost,rollouts_per_role=(fit.SIZE+2)*fit.BATCH*fit.GEN)


def combine():
    panels = {k:json.loads((ROOT/f"report-{k}.json").read_text()) for k in BODIES}
    stats = training()
    cpu = stats["cpu"]+sum(v["active_cpu"]+v["audit_cpu"] for v in panels.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(study="CL2056",training=stats,panels=panels,cpu=cpu),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    for k in sys.argv[1:]:
        combine() if k=="summary" else inspect(k)
