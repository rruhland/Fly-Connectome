"""CL2020. Independent contact reissue, history-clustered effects and prior retention."""
from collections import Counter
from hashlib import sha256
import json
from time import process_time

import numpy as np

from . import joint_reserve_panel as panel, small_wave_report as old
from .joint_reserve_panel import ROOT, archive

c = archive.c
load = archive.load


def separation(sample, end, count):
    """Peak surface-to-ball normal clearance during each awarded flight."""
    span = sample[:end].reshape(-1,26)
    ids = np.flatnonzero(span[:,c.CLOSING]>0)
    if len(ids)<count+1 and count:
        raise ValueError("Missing contact")
    stop = next(iter(np.flatnonzero(span[:,c.LIVE]==0)),len(span))
    info = []
    for j in range(1,count+1):
        last = ids[j+1] if j+1<len(ids) else stop
        arc = span[ids[j]:last]
        gap = ((arc[:,c.BALL]-arc[:,c.FACE])*arc[:,c.NORMAL]).sum(axis=1)-.026
        info.append(float(gap.max()*1000.))
    return info


def clearance(params, histories):
    """Supplementary moving-face criterion. Do not change the registered score."""
    cases = [r for g in histories for r in g[1:]]
    p = np.array(params)[:,1:].reshape(len(cases),192)
    trails = []
    for start in range(0,len(cases),40):
        rows = cases[start:start+40]
        dense = c.Court(p[start:start+40]).advance([r["command"] for r in rows],dense=True)
        trails.extend(separation(a,r["end"],r["power"]) for a,r in zip(dense,rows,strict=True))
    counts = np.asarray([np.cumprod(np.array(v)>=45.).sum() for v in trails])
    first = [v[0] for v in trails if v]
    return dict(n=len(trails),runs=(counts[:,None]>=old.earlier.LEVELS).sum(axis=0),
                total=counts.sum(),first_quantiles_mm=np.quantile(first,[.1,.5,.9]) if first else None,
                peak_mm=trails)


def summary(rows):
    score = archive.audit.summary(rows)
    score.update(total50=sum(r["strict"] for r in rows),late=sum(r["late"] for r in rows),
                 choices=Counter(map(str,(r["choice"] for r in rows))),
                 distribution=np.bincount([r["power"] for r in rows]))
    return score


def transaction(games, ids, columns):
    """Separate episode pairs gained/lost and sums clustered by installation."""
    counts = {k:np.array([[r["power"] for r in g] for g in v])[:,columns] for k,v in games.items()}
    result = {}
    for key,x in counts.items():
        effects = {}
        for j in (1,2,3):
            a,b = x>=j,counts["initial"]>=j
            effects[str(j)] = dict(old.earlier.aggregate(b.astype(int)-a,ids,True),
                                   gained=(b&~a).sum(),lost=(a&~b).sum())
        result[key] = dict(effects=effects,returns=old.earlier.aggregate(counts["initial"]-x,ids,True))
    return result


def panel_score(name, roster, games):
    # Reissue all trajectories under their respective motion and arrival laws.
    score = old.report(name,roster,games)
    n,t = np.shape(roster["params"])[:2]
    ids = np.arange(n)//(3 if name=="weak" else 1)
    cols = np.arange(t)
    detail = {}
    for k,v in games.items():
        detail[k] = dict(second=summary([g[1] for g in v]),
                         later=summary([r for g in v for r in g[2:]]),
                         choices=Counter(str(r["choice"]) for g in v for r in g[1:]))
        if k in ("prior","initial","shoulder","frozen"):
            detail[k]["clearance"] = clearance(roster["params"],v)
    score.update(detail=detail, effects=transaction(games,ids,cols>0))
    if name=="weak":
        score["signs"] = {str(s):transaction({k:v[j::3] for k,v in games.items()},
                                             ids[::3],cols>0) for j,s in enumerate(archive.SIGNS)}
    if name=="change":
        score["changes"] = {}
        for label,which in (("settling",slice(None,8)),("both",slice(8,None))):
            score["changes"][label] = {
                step:{k:summary([r for h in v[which] for i,r in enumerate(h) if mask[i]])
                      for k,v in games.items()} for step,mask in old.earlier.intervals(name,t)}
    return score


def compact(score):
    aggregate = score["groups"]["all"]
    result = {}
    for key,values in aggregate["after"]["scores"].items():
        hold = values["hold"]["face"]["length"]
        detail = score["detail"][key]
        out = {field:values[field] for field in
               ("n","armed","late","powers","total50","runs","strict","distribution","median",
                "peak","issued","measured")}
        out.update(held_mm=hold,by_offer=aggregate["by_offer"][key]["power"],
                   second=detail["second"]["powers"],later=detail["later"]["powers"])
        if "clearance" in detail:
            out["moving_45_runs"] = detail["clearance"]["runs"]
        result[key] = out
    return result


def main():
    start = process_time()
    if panel.pins()!=panel.LOCK.read_text():
        raise ValueError("Changed input")
    cpu = {k:load(ROOT/f"{k}.json.gz")["cpu"]
           for k in ("pilot","pilot-report","association","association-report")}
    for key in ("fit","credit","response"):
        with np.load(ROOT/f"{key}.npz") as data:
            cpu[key] = float(data["cpu"])
    rosters = load(ROOT/"roster.json.gz")
    reports = {}
    for name,modes in panel.MODES.items():
        data = load(ROOT/f"{name}.json.gz")
        if data["name"]!=name or data["lock"]!=sha256(panel.LOCK.read_bytes()).hexdigest():
            raise ValueError("Study changed")
        if tuple(data["games"])!=modes:
            raise ValueError("Missing comparison")
        score = panel_score(name,rosters[name],data["games"])
        reports[name] = score
        cpu[name] = data["cpu"]
        print(name,{k:s["powers"] for k,s in compact(score).items()},round(process_time()-start,1),
              flush=True)
    cpu["report"] = process_time()-start
    print("cpu",cpu,sum(cpu.values()),flush=True)
    archive.save(ROOT/"report.json.gz",dict(panels=reports,cpu=cpu))
    result = dict(study="CL2020",scope="Simulated paired cameras, stationary Ready resets",
                  methods=dict(initial="Learned sparse associations",prior="CL1992",
                               once="Stop after one accepted update",frozen="No updates",
                               wrong="Permute practice assignments",sparse="Fixed posture",
                               shoulder="CL2011"),
                  levels=[1,2,3,4,8],period="Second and later offers except by_offer includes all",
                  motion=["speed_rad_s","jerk_rad_s3","jerk_per_speed_s2","rapid_turns_s"],
                  panels={k:compact(v) for k,v in reports.items()},
                  effects={k:v["effects"] for k,v in reports.items()},cpu=cpu,cpu_seconds=sum(cpu.values()))
    with (ROOT/"summary.json").open("x") as out:
        json.dump(result,out,allow_nan=False,indent=2,default=lambda a:a.tolist())
        out.write("\n")


if __name__=="__main__":
    main()
