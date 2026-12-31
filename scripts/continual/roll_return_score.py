"""CL2001. Reissue and verify each simulated trajectory, then score all offers."""
from collections import Counter
import csv
from dataclasses import asdict
import json
from time import process_time

import numpy as np

from . import roll_return_panel as bank
from . import descent_reference as gravity, rebound_motion as motion
from . import edge_return_crossings as crossings
from .roll_return import MODES
from .speed_curve import Reading

PHASES = dict(all=range(6),first=(0,),new=(0,2),change=(2,),repeat=(1,3,5),
              returned=(4,),known=(1,3,4,5))
OPTIONS = (("prior","zero"),("prior","level"),("live","prior"),
           ("rotated","live"),("rotated","zero"),("rotated","level"))
AUDIT = bank.s.audit
RUN_LENGTHS = (1,2,3,4,8)


def reissue(p,record):
    """Independent mechanical check. No physics information goes back to a player."""
    bank.replay.verify(record)
    commands = np.asarray(record["command"])
    assert commands.shape==(60,5)
    world = bank.s.c.Court(p)
    dense = world.advance(commands[None],dense=True)
    extra = world.advance(np.repeat(commands[None,-1:],15,axis=1))
    active = np.zeros((1,len(commands)),bool)
    begin,end = record["start"],record["end"]
    active[:,begin:end] = True
    again, = AUDIT.measured(dense,commands[None],active,extra)
    for k,v in again.items():
        if isinstance(v,list):
            np.testing.assert_allclose(v,record[k],atol=1.e-11,rtol=0.)
        else:
            assert v==record[k],k
    if end-begin>=15:
        for key,points in (("issued",commands[begin:begin+15]),
                           ("measured",dense[0,begin:begin+15,-1,bank.s.c.Q])):
            first = np.vstack([np.zeros(5),points])
            observed = AUDIT.motion(first[None])[0]
            np.testing.assert_allclose(observed,record["early_"+key],atol=1.e-11,rtol=0.)
    else:
        assert "early_issued" not in record and "early_measured" not in record
    return dense


def verify_memory(history,record):
    """Reconstruct the direction used from this arm's earlier completed lessons."""
    slot = record["slot"]
    axes = [] if slot is None else history.setdefault(slot,[])
    if not record["learned"]:
        # A failed empty-blade center check invalidates the old slot.
        axes.clear()
    assert len(axes)==record["learned"]
    if record["signal"]=="prior":
        assert axes and record["estimate"]==record["prior"]
        assert record["roll"]==asdict(gravity.combine(axes))
    if record["update"] is not None:
        axes.append(gravity.Axis(**record["update"]))


def cause(dense,record):
    """First unpowered return, using the same order as CL1968's motion limits."""
    if not record["active"]:
        return "wait"
    index = record["power"]+1
    if len(record["hits"])<=index:
        path = crossings.trace(dense,record)
        if path["miss"] is not None and len(path["hits"])==index:
            return "disk" if path["miss"][8]<=path["end"] else "disk_after_expiry"
        return "no_contact"
    lift,rise,_,time,*_ = record["hits"][index]
    if time>record["end"]/30.+1.e-8:
        return "after_expiry"
    if lift<=.05:
        return "slow"
    return "short" if rise<.045 else "peak_truncated"


def verify(data,root,indices,modes):
    assert len(data)==len(indices)*6
    unique = {(r["i"],r["j"]):r for r in data}
    assert len(unique)==len(data)
    misses = {}
    for i in indices:
        learning = {m:bank.agent() for m in modes}
        history = {m:{} for m in modes}
        for j,(p,seed,config,stage) in enumerate(bank.schedule(root,i)):
            r = unique[i,j]
            assert r["seed"]==seed and r["stage"]==stage and r["group"]==bank.FAMILY[i]
            assert r["tilt"]==p[108] and r["roll"]==config[2].angle
            records = r["arms"]
            assert set(records)==set(modes)
            assert len({v["start"] for v in records.values()})==1
            for key,v in records.items():
                misses[i,j,key] = cause(reissue(p,v),v)
                verify_memory(history[key],v)
                actor = learning[key]
                assert actor.save()==v["before"]
                actor.update(Reading(**v["reading"]) if v["reading"] else None)
                assert actor.save()==v["after"]
                assert v["active"]==(v["decision"] is not None)
                if v["active"]:
                    assert abs(v["start"]/30.-v["decision"])<1.e-7
                assert v["late"]==bool(v["hits"] and v["active"] and
                                      v["start"]/30.>=v["hits"][0][3])
                if key=="zero":
                    assert v["signal"]=="missing" and not v["estimate"]["present"]
                if key=="prior":
                    assert v["estimate"]==v["prior"]
                if v["signal"]=="provisional":
                    assert not v["prior"]["present"] and key in ("live","rotated")
                if j==0:
                    assert not v["prior"]["present"] and v["learned"]==0
    return misses


def q(v):
    return np.percentile(v,[0,50,95,100]).tolist() if len(v) else None


def trajectory(rows):
    data = AUDIT.summary(rows)
    data["registered"] = sum(r["registered"] for r in rows)
    data["histogram"] = dict(Counter(str(r["power"]) for r in rows))
    data["strict_powers"] = sum(r["strict"] for r in rows)
    data["physical"] = [sum(r["total"]>=n for r in rows) for n in range(1,7)]
    data["total_hits"] = sum(r["total"] for r in rows)
    data["interval_ms"] = q([1000.*(r["hits"][0][3]-r["decision"])
                             for r in rows if r["active"] and r["hits"]])
    data["late"] = sum(r["late"] for r in rows)
    data["stops"] = dict(Counter(r["stop"] for r in rows))
    data["gravity"] = sum(r["update"] is not None for r in rows)
    data["updates"] = sum(r["after"]!=r["before"] for r in rows)
    data["passive_gravity"] = sum(not r["active"] and r["update"] is not None for r in rows)
    data["decision_ms"] = q([r["decision_ms"][-1] for r in rows])
    data["over_budget"] = sum(r["decision_ms"][-1]>1000./30 for r in rows)
    data["max_travel"] = max(r["travel"] for r in rows)
    return data


def orientation(data,mode):
    rows = [r["arms"][mode] for r in data]
    targets = np.rad2deg([r["tilt"] for r in data])
    estimates = np.rad2deg([r["estimate"]["tilt"] if r["estimate"]["present"] else 0.
                            for r in rows])
    seen = np.array([r["estimate"]["present"] for r in rows])
    err = abs(estimates-targets)
    roll = [np.rad2deg(abs(r["roll"]-v["roll"]["roll"])) for r,v in zip(data,rows) if v["roll"]]
    return dict(n=len(data),seen=int(np.sum(seen)),mae=float(err.mean()),absolute=q(err),
                measured=float(err[seen].mean()) if seen.any() else None,
                above_one=int(np.sum(err>1.)),above_bias=int(np.sum(err>1.5)),
                sign=int(np.sum(estimates*targets>0)),
                prior=sum(r["prior"]["present"] for r in rows),
                slot_matches=sum(r["stage"]==v["slot"] for r,v in zip(data,rows)),
                cues=dict(Counter(r["signal"] for r in rows)),
                roll_seen=len(roll),roll_error=q(roll))


def early(data,modes):
    joint = [r for r in data if all("early_measured" in r["arms"][m] for m in modes)]
    n = len(joint)
    result = dict(n=n)
    if n:
        for m in modes:
            result[m] = {k:np.mean([r["arms"][m]["early_"+k] for r in joint],axis=0).tolist()
                         for k in ("issued","measured")}
    return result


def contrast(data,active,control):
    """Compare matched releases and setup totals separately."""
    rows = [(r["i"],r["arms"][active],r["arms"][control]) for r in data]
    groups = sorted({i for i,_,_ in rows})
    def measure(key):
        delta = [a[key]-b[key] for i,a,b in rows]
        grouped = [sum(a[key]-b[key] for i,a,b in rows if i==setting) for setting in groups]
        def wins(v):
            return [sum(i>0 for i in v),sum(i==0 for i in v),sum(i<0 for i in v)]
        return dict(delta=sum(delta),rows=wins(delta),setups=wins(grouped),differences=grouped,
                    leave_one_out=[sum(delta)-v for v in grouped])
    result = {key:measure(key) for key in ("power","strict","total")}
    for key in ("power","strict"):
        x,y = np.array([(a[key],b[key]) for _,a,b in rows]).T
        met,previous = (v[:,None]>=RUN_LENGTHS for v in (x,y))
        result[key].update(gained=(met&~previous).sum(0).tolist(),
                           displaced=(previous&~met).sum(0).tolist(),
                           retained=(previous&met).sum(0).tolist())
    for key in ("issued","measured"):
        delta = np.array([np.subtract(a[key],b[key]) for _,a,b in rows])
        result[key] = dict(mean=delta.mean(0).tolist(),rms=q(delta[:,0]),reversals=q(delta[:,3]))
    return result


def phase(data):
    estimates = {m:orientation(data,m) for m in MODES}
    metrics = {m:trajectory([r["arms"][m] for r in data]) for m in MODES}
    pairs = {a+"_"+b:contrast(data,a,b) for a,b in OPTIONS}
    return dict(tilt=estimates,trial=metrics,pairs=pairs,matched=early(data,MODES))


def movement(data):
    """Reissue all axes through the first half-second of holding after expiry."""
    params = {(i,j):p for i in range(len(bank.FAMILY))
              for j,(p,*_) in enumerate(bank.schedule(bank.SEED,i))}
    p = np.array([params[r["i"],r["j"]] for r in data])
    records = {m:[r["arms"][m] for r in data] for m in MODES}
    issued = {m:motion.issue(rows,p) for m,rows in records.items()}
    out = {}
    for group in ("all","new","known"):
        mask = np.array([r["j"] in PHASES[group] for r in data])
        metrics = {m:motion.summary(x,mask) for m,x in issued.items()}
        pairs = {}
        for a,b in OPTIONS:
            pairs[a+"_"+b] = dict(axes=motion.speed_match(issued[a],issued[b],mask),
                                   timing=motion.altered(issued[a],issued[b],records[b],mask))
        out[group] = dict(trial=metrics,pairs=pairs)
    return out


def summarize(data,misses):
    groups = {k:phase([r for r in data if r["j"] in select]) for k,select in PHASES.items()}
    by_setup = []
    for i,kind in enumerate(bank.FAMILY):
        values = sorted((r for r in data if r["i"]==i),key=lambda r:r["j"])
        setups = {}
        for m in MODES:
            attempts = [r["arms"][m] for r in values]
            setups[m] = {key:[r[key] for r in attempts] for key in
                         ("power","strict","total","start","end","signal","slot","learned")}
            setups[m]["tilt"] = np.rad2deg([a["estimate"]["tilt"] for a in attempts]).tolist()
            setups[m]["next_loss"] = [misses[i,r["j"],m] for r in values]
        by_setup.append(dict(index=i,family=kind,groups=setups,
                             tilts=np.rad2deg([r["tilt"] for r in values]).tolist(),
                             rolls=np.rad2deg([r["roll"] for r in values]).tolist()))
    return dict(groups=groups,setups=by_setup,run_lengths=RUN_LENGTHS,motion=movement(data))


def report():
    start = process_time()
    a,b = bank.load("pilot"),bank.load("held")
    verify(a["rows"],bank.PILOT,(1,),("live","rotated"))
    misses = verify(b["rows"],bank.SEED,range(len(bank.FAMILY)),MODES)
    result = summarize(b["rows"],misses)
    result["cost"] = dict(pilot=a["cpu"],held=b["cpu"],analysis=process_time()-start)
    result["cpu"] = sum(result["cost"].values())
    return result


def table(data):
    yield ["visits","mode","n","active","late","estimates","mae_deg","powered_45",
           "powered_50","opens","pairs","triples","first_contact_powered","contacts",
           "issued_speed","issued_jerk","issued_reversals","measured_speed",
           "measured_jerk","measured_reversals","max_counts","gravity_updates","rate_updates"]
    for phase,x in data["groups"].items():
        for name,r in x["trial"].items():
            a = x["tilt"][name]
            motion = [round(r[k][i],5) for k in ("issued","measured") for i in (0,1,3)]
            yield [phase,name,r["n"],r["armed"],r["late"],a["seen"],round(a["mae"],5),
                   r["powers"],r["strict_powers"],*r["runs"][:3],r["first"],r["total_hits"],
                   *motion,r["max_travel"],r["gravity"],r["updates"]]


if __name__=="__main__":
    summary = report()
    with (bank.ROOT/"summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    with (bank.ROOT/"results.csv").open("x",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(table(summary))
    print(summary["cost"])
