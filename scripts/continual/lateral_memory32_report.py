"""CL2032. Verify every action and receipt history and score after expiry checks."""
import json
import sys
from time import process_time
import numpy as np
from . import lateral_memory32_panel as panel, small_retain_report as old
from .lateral_memory32_panel import ROOT,archive,trial

METRICS = ("power","strict","both","both50")


def verify(game,params,mode):
    c = trial.c
    for g in game:
        prior = trial.live.prior.player("curve")
        m = trial.motor.Memory(trial.motor.CANDIDATES.get(mode,trial.motor.CANDIDATES["drift"]))
        for row in g:
            assert prior.save()==row["before"] and row["memory"]==m.value and row["count"]==m.count
            state = prior.estimate().values()
            np.testing.assert_array_equal(row["state"],state)
            want = m.adjustment(state)*(-1. if mode=="reverse" else 1.)
            np.testing.assert_array_equal(want,row["offset"])
            reading = trial.live.records.practice.read_public(row)
            signal = trial.motor.evidence(row["side"],reading)
            assert (row["signal"] is None)==(signal is None)
            if signal is not None:
                for key,x in signal.items():
                    np.testing.assert_array_equal(x,row["signal"][key])
            if mode!="frozen":
                prior.update(reading)
            if mode not in ("prior","frozen") and (mode!="once" or not m.count):
                m.update(signal)
            assert prior.save()==row["after"] and m.value==row["updated"]
    rows = [r for g in game for r in g]
    tapes = old.single.replay(c.Court(params),rows)
    for i in range(0,len(rows),36):
        sl = slice(i,i+36)
        block = rows[sl]
        u = tapes["u"][sl]
        clock = np.arange(u.shape[1])[None]
        active = (clock>=tapes["start"][sl,None])&(clock<tapes["end"][sl,None])
        velocity = np.diff(u,axis=1,prepend=0.)
        acceleration = np.diff(velocity,axis=1,prepend=0.)
        assert np.max(abs(u))<=34 and np.max(abs(velocity))<=8 and not u[:,:,[0,4]].any()
        assert not velocity[~active].any() and not (abs(acceleration[active])>4).any()
        world = c.Court(params[sl])
        dense = world.advance(u,dense=True)
        tail = world.advance(np.repeat(u[:,-1:],15,axis=1))
        verified = archive.audit.measured(dense,u,active,tail)
        for row,check,lane in zip(block,verified,dense,strict=True):
            for key in ("active","power","strict","hits","first"):
                assert row[key]==check[key]
            assert trial.score(lane,row)=={k:row[k] for k in ("both","both50","mm")}
    return tapes


def scores(rows):
    supported = [r for r in rows if r["signal"] is not None]
    aligned = [abs(r["signal"]["when"]-r["hits"][1][3]) for r in supported if len(r["hits"])>=2]
    data = dict(n=len(rows),active=sum(r["active"] for r in rows),late=sum(r["late"] for r in rows),
                samples=sum(len(r["side"]) for r in rows),frames=sum(r["frames"] for r in rows),
                optical=sum(r["reading"] is not None for r in rows),signals=len(supported),
                aligned=sum(t<=.035 for t in aligned),tilt=sum(r["tilt"] is not None for r in rows),
                prior=sum(r["count"]>0 for r in rows),prior2=sum(r["count"]>=2 for r in rows),
                offsets=sum(any(r["offset"]) for r in rows),updated=sum(r["updated"]!=r["memory"] for r in rows))
    for key in METRICS:
        values = np.array([r[key] for r in rows])
        data[key] = dict(total=values.sum(),runs=(values[:,None]>=old.LEVELS).sum(axis=0),
                         median=np.median(values),peak=values.max())
    return data


def compare(games,ids,mask):
    result = {}
    for key in METRICS:
        v = {k:np.array([[r[key] for r in g] for g in series])[:,mask] for k,series in games.items()}
        delta = {}
        for k,x in v.items():
            if k=="drift":
                continue
            trial_scores = v["drift"]
            diff = dict(total=old.aggregate(trial_scores-x,ids,True))
            for i in (1,2,3,4,8):
                change = (trial_scores>=i).astype(int)-(x>=i)
                diff[str(i)] = dict(old.aggregate(change,ids,i in (1,2,3)),
                                    gain=(change>0).sum(),loss=(change<0).sum())
            delta[k] = diff
        result[key] = delta
    return result


def analyze(spec,games):
    n,t = np.shape(spec["params"])[:2]
    params = np.asarray(spec["params"]).reshape(-1,192)
    tapes = {}
    result = {}
    mask = (np.arange(n*t)%t)>0
    for k,v in games.items():
        for g,p in zip(v,games["prior"],strict=True):
            assert all(g[0][k]==value for k,value in p[0].items() if k not in ("updated","after"))
        tapes[k] = verify(v,params,k)
        rows = [r for g in v for r in g]
        after = [r for g in v for r in g[1:]]
        result[k] = dict(first=scores([g[0] for g in v]),after=scores(after),all=scores(rows),
                         earlier=scores([r for g in v for r in g[:-1]]),
                         by_offer=[scores([g[j] for g in v]) for j in range(t)],
                         by_group={name:scores([r for i,g in enumerate(v) if spec["groups"][i]==name for r in g[1:]])
                                   for name in trial.GROUPS},
                         motion=old.summarize(after,mask,tapes[k],detail=True))
    for key in games:
        if key=="drift":
            continue
        result[key]["contrast"] = old.motion.speed_match(tapes["drift"],tapes[key],mask)
        rows = [r for g in games[key] for r in g]
        result[key]["changes"] = old.motion.altered(tapes["drift"],tapes[key],rows,mask)
        second = np.arange(n*t)%t==1
        result[key]["second"] = old.motion.altered(tapes["drift"],tapes[key],rows,second)
    return dict(scores=result,effects=compare(games,np.arange(n),np.arange(t)>0))


def sample(name):
    return archive.load(ROOT/f"{name}.json.gz") if name.startswith("pilot-") else panel.assemble(name)


def analyze_one(name):
    start = process_time()
    record = sample(name)
    data = analyze(record["roster"],record["games"])
    print(name,len(record["roster"]["params"]),round(process_time()-start,2),flush=True)
    archive.save(ROOT/f"{name}-scores.json.gz",dict(data,cpu=process_time()-start,calls=record["calls"],
                                                 play=record["cpu"]))


def pooled(prefix):
    raw = [sample(prefix+k) for k in panel.SECTIONS]
    games = {k:raw[0]["games"][k]+raw[1]["games"][k] for k in raw[0]["games"]}
    n,t = np.shape(raw[0]["roster"]["params"])[:2]
    effects = compare(games,np.tile(np.arange(n),2),np.arange(t)>0)
    results = {}
    for k,v in games.items():
        rows = [r for g in v for r in g[1:]]
        results[k] = dict(scores(rows),issued=np.mean([r["issued"] for r in rows],axis=0),
                          measured=np.mean([r["measured"] for r in rows],axis=0),
                          by_group={label:scores([r for i,g in enumerate(v)
                                   if raw[0]["roster"]["groups"][i%n]==label for r in g[1:]])
                                    for label in trial.GROUPS})
    return dict(effects=effects,scores=results)


def main():
    start = process_time()
    cpu,stats = {"signal":archive.load(ROOT/"signal.json.gz")["cpu"]},{}
    for prefix in ("pilot-",""):
        for level in panel.SECTIONS:
            k = prefix+level
            data = archive.load(ROOT/f"{k}-scores.json.gz")
            cpu[k] = data["play"]
            cpu[k+"-scores"] = data["cpu"]
            stats[k] = dict(calls=data["calls"],scores={key:{m:v[m] for m in ("all","after","earlier")}
                                                      for key,v in data["scores"].items()})
        data = pooled(prefix)
        archive.save(ROOT/f"{prefix}combined.json.gz",data)
        stats[prefix+"combined"] = dict(scores=data["scores"],changes={k:{other:{j:{f:a for f,a in b.items()
                             if f!="per_history"} for j,b in val.items()} for other,val in delta.items()}
                             for k,delta in data["effects"].items()})
    cpu["summary"] = process_time()-start
    with (ROOT/"summary.json").open("x") as stream:
        json.dump(dict(study="CL2032",cpu=cpu,total_cpu=sum(cpu.values()),stats=stats),stream,
                  indent=2,default=lambda x:x.tolist(),allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    for name in sys.argv[1:]:
        main() if name=="summary" else analyze_one(name)
