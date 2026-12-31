"""CL2012. Audit memory against the independently rendered empty exposure and reissue."""
from collections import Counter
import csv
from dataclasses import asdict
import json
from time import process_time

import cv2
import numpy as np

from . import roll_play_panel as panel, roll_return_score as prior

old = panel.old
motor = panel.player
MODES = motor.MODES
COMPARISONS = (("carry","live"),("carry","current"),("carry","latest"),("carry","frozen"),
               ("carry","short"),("current","live"),("current","frozen"),("short","live"))
PHASES = dict(all=range(6),ordinary=range(5),remount=(1,2,4),first=(0,),after_one=(1,),
              after_two=(2,),different=(3,),returned=(4,),slant=(5,),novel=(0,3))
q = prior.q


def empty(p,seed,config):
    """Recreate only the empty side image and descriptors for memory validation."""
    side,_,rig,wall,slant = config
    pair = old.s.cam._Stream(side,False,rig,"mjpg",6*seed)
    pair.full.background = old.room.background(rig.table(),wall,"texture",slant)
    initial = old.s.cam.geometry(old.s.c.Court(p).start[0])
    image = old.hand._Exposure(pair.full,side,None,initial).ready.bgr
    mark = motor.optical.face.detect(image)
    return mark,motor.optical.features(image) if mark else None


def verify_lens(library,mark,view,v):
    """Check the rank, stored evidence count and value from earlier clips alone."""
    if library.mode in ("current","frozen"):
        assert not library.lessons
    if library.mode=="latest":
        assert len(library.lessons)<=1
    assert v["learned"]==len(library.lessons)
    axis,rank = library.recall(view)
    assert v["slot"]==rank
    reading = motor.gravity.tilt(mark.normal if mark else None,axis)
    assert asdict(reading)==v["prior"]
    if reading.present:
        assert v["initial_signal"]=="registered" and v["onset"]==v["prior"]
    else:
        assert v["initial_signal"] in ("missing","provisional")
    if v["refined"] is None:
        assert v["onset"]==v["estimate"] and v["initial_signal"]==v["signal"]
    else:
        assert v["decision"]<v["refined"]<v["end"]/30.
        assert v["signal"] in ("ordinary","interior")
    if library.mode=="short":
        assert v["initial_signal"]!="provisional"
        assert v["source"] in (None,"interior")
        assert v["signal"]!="ordinary"
    assert (v["update"] is None)==(v["source"] is None)
    if v["update"] is not None:
        library.remember(view,motor.gravity.Axis(**v["update"]))


def verify(rows,root,indices,modes):
    """Reissue all commands, reconstruct public updates and check identical prefixes."""
    assert len(rows)==6*len(indices)
    dense,misses,params,paths = [],[],[],[]
    for i in indices:
        learners = {mode:panel.actor(mode) for mode in modes}
        visits = {}
        for j,(p,seed,config) in enumerate(panel.schedule(root,i)):
            r = rows[len(dense)]
            assert (r["i"],r["j"],r["seed"],r["group"])==(i,j,seed,panel.FAMILY[i])
            assert r["tilt"]==p[108] and r["roll"]==config[2].angle
            assert tuple(r["arms"])==modes
            assert len({v["start"] for v in r["arms"].values()})==1
            mark,view = empty(p,seed,config)
            params.append(p)
            frames,loss,trace = {},{},{}
            for mode,v in r["arms"].items():
                learner,library = learners[mode]
                assert v["before"]==learner.save()
                learner.update(prior.Reading(**v["reading"]) if v["reading"] else None)
                assert v["after"]==learner.save()
                if mode=="frozen":
                    assert v["before"]==v["after"] and v["learned"]==0
                if mode=="live":
                    prior.verify_memory(visits,v)
                    assert v["onset"]==v["estimate"] and v["refined"] is None
                else:
                    verify_lens(library,mark,view,v)
                assert v["active"]==(v["decision"] is not None)
                if v["active"]:
                    assert abs(v["decision"]-v["start"]/30.)<1.e-7
                assert v["late"]==bool(v["hits"] and v["active"] and v["start"]/30.>=v["hits"][0][3])
                replay = prior.reissue(p,v)
                frames[mode] = replay[0,:,-1,old.s.c.Q]
                loss[mode] = prior.cause(replay,v)
                trace[mode] = prior.crossings.trace(replay,v)
            if j==0 and "current" in modes:
                arms = r["arms"]
                reference = arms["current"]
                for mode in ("carry","latest","frozen"):
                    assert arms[mode]["command"]==reference["command"]
                t = round(reference["refined"]*30.) if reference["refined"] else 60
                assert arms["live"]["command"][:t]==reference["command"][:t]
            dense.append(frames)
            misses.append(loss)
            paths.append(trace)
    return np.stack(params),dense,misses,paths


def tilt(rows,mode):
    targets = np.rad2deg([r["tilt"] for r in rows])
    values = [r["arms"][mode] for r in rows]
    out = {}
    for stage in ("prior","onset","estimate"):
        seen = np.array([v[stage]["present"] for v in values])
        angle = np.rad2deg([v[stage]["tilt"] if v[stage]["present"] else 0. for v in values])
        error = abs(angle-targets)
        out[stage] = dict(seen=int(seen.sum()),mae=float(error.mean()),absolute=q(error),
                          conditional=float(error[seen].mean()) if seen.any() else None,
                          sign=int(sum(angle*targets>0.)),above=int(sum(error>1.5)))
    refined = [v for v in values if v["refined"] is not None]
    out["refinement"] = dict(n=len(refined),source=dict(Counter(v["signal"] for v in refined)),
        time=q([v["refined"] for v in refined]),
        before_second=sum(len(v["hits"])>1 and v["refined"]<v["hits"][1][3] for v in refined),
        before_third=sum(len(v["hits"])>2 and v["refined"]<v["hits"][2][3] for v in refined))
    out["initial"] = dict(Counter(v["initial_signal"] for v in values))
    out["lessons"] = dict(Counter(v["source"] or "none" for v in values))
    return out


def axis_metrics(series):
    """All five individual axes and Euclidean whole-arm values on the same reads."""
    metrics = [prior.AUDIT.motion(series)]
    metrics.extend(prior.AUDIT.motion(series[:,:,j:j+1]) for j in range(5))
    return np.stack(metrics,axis=1)


def common(a,b,frames):
    """Use unrounded simulated joint positions from the independent reissue.

    Compare from the same activation up to the earlier expiry. Count the
    position before activation as the origin of the first velocity.
    """
    n = len(a)
    output = {}
    start = np.array([r["start"] for r in a])
    stop = np.array([min(x["end"],y["end"]) for x,y in zip(a,b,strict=True)])
    for kind,data in (("issued",[np.array([r["command"] for r in entries]) for entries in (a,b)]),
                      ("measured",frames)):
        values = np.zeros((2,n,6,4))
        source = np.pad(np.stack(data),((0,0),(0,0),(1,0),(0,0)))
        for duration in set(stop-start):
            if duration<3:
                continue
            pick = np.flatnonzero(stop-start==duration)
            times = start[pick,None]+np.arange(duration+1)
            series = source[:,pick[:,None],times,:]
            metrics = axis_metrics(series.reshape(-1,duration+1,5))
            values[:,pick] = metrics.reshape(2,len(pick),6,4)
        output[kind] = values
    return dict(**output,ticks=stop-start)


def overlap(data,mask):
    take = mask & (data["ticks"]>=3)
    def scores(axis,subset):
        out = dict(n=int(subset.sum()),reads=int(data["ticks"][subset].sum()))
        if out["n"]:
            for kind in ("issued","measured"):
                out[kind] = data[kind][:,subset,axis].mean(axis=1).tolist()
        return out
    matches = []
    for j in range(6):
        x,y = data["measured"][:,:,j,0]
        matches.append(scores(j,take & (y>1.e-6) & (abs(x-y)<=.1*y)))
    return dict(common=[scores(j,take) for j in range(6)],speed_matched=matches)


def movement(rows,params,dense):
    records = {m:[r["arms"][m] for r in rows] for m in MODES}
    issued = {m:prior.motion.issue(records[m],params) for m in MODES}
    frames = {m:np.stack([r[m] for r in dense]) for m in MODES}
    overlap_data = {(a,b):common(records[a],records[b],[frames[a],frames[b]]) for a,b in COMPARISONS}
    result = {}
    for name in ("all","remount","first","returned","slant"):
        mask = np.array([r["j"] in PHASES[name] for r in rows])
        trial = {m:prior.motion.summary(issued[m],mask) for m in MODES}
        pairs = {}
        for a,b in COMPARISONS:
            pairs[f"{a}_{b}"] = dict(early=prior.motion.speed_match(issued[a],issued[b],mask),
                active=overlap(overlap_data[a,b],mask),
                timing=prior.motion.altered(issued[a],issued[b],records[b],mask))
        result[name] = dict(trial=trial,pairs=pairs)
    return result


def geometry(paths,a,b):
    """Exploratory. Only joint active contacts with the preceding powers intact."""
    result = []
    for j in range(3):
        pairs = []
        for row in paths:
            x,y = row[a],row[b]
            if any(not p["active"] or len(p["hits"])<=j or p["hits"][j][8]>p["end"]
                   or p["power"]<j-1 for p in (x,y)):
                continue
            pairs.append((x["hits"][j],y["hits"][j]))
        record = dict(n=len(pairs))
        if pairs:
            values = np.array(pairs)
            radius = values[:,:,2]
            speed = abs(values[:,:,7])
            record.update(median_radius_mm=np.median(radius,axis=0).tolist(),
                nearer=int(sum(radius[:,0]<radius[:,1])),farther=int(sum(radius[:,0]>radius[:,1])),
                median_side_mm_s=np.median(speed,axis=0).tolist(),
                slower=int(sum(speed[:,0]<speed[:,1])),faster=int(sum(speed[:,0]>speed[:,1])))
        result.append(record)
    return result


def summarize(rows,params,dense,losses,paths):
    groups = {}
    for phase,selected in PHASES.items():
        data = [r for r in rows if r["j"] in selected]
        failures = [x for x,r in zip(losses,rows,strict=True) if r["j"] in selected]
        trials,angles = {},{}
        for mode in MODES:
            entries = [r["arms"][mode] for r in data]
            trials[mode] = dict(prior.trajectory(entries),
                next_loss=dict(Counter(d[mode] for d in failures)),
                active_reads=sum(max(0,r["end"]-r["start"]) for r in entries))
            angles[mode] = tilt(data,mode)
        pairs = {f"{a}_{b}":prior.contrast(data,a,b) for a,b in COMPARISONS}
        selected_paths = [x for x,r in zip(paths,rows,strict=True) if r["j"] in selected]
        for a,b in COMPARISONS:
            pairs[f"{a}_{b}"]["geometry"] = geometry(selected_paths,a,b)
        groups[phase] = dict(trial=trials,tilt=angles,pairs=pairs,early=prior.early(data,MODES))
    return dict(groups=groups,motion=movement(rows,params,dense),losses=losses)


def study():
    archives = [panel.load(f"study-{i}") for i in range(len(panel.FAMILY))]
    return [row for a in archives for row in a["rows"]],sum(a["cpu"] for a in archives)


def report():
    cv2.setNumThreads(1)
    start = process_time()
    pilot = panel.load("pilot")
    verify(pilot["rows"],panel.PILOT,(1,),panel.PILOT_MODES)
    rows,cpu = study()
    audit = verify(rows,panel.SEED,range(len(panel.FAMILY)),MODES)
    result = summarize(rows,*audit)
    result["cost"] = dict(pilot=pilot["cpu"],study=cpu,analysis=process_time()-start)
    result["cpu"] = sum(result["cost"].values())
    return result


def table(result):
    yield ["phase","mode","n","active","late","registered_prior","onset_mae","revisions",
           "final_mae","powers_45","powers_50","opens","pairs","triples","four","eight",
           "first_power","total","issue_speed","issue_jerk","issue_normalized","issue_turns",
           "measured_speed","measured_jerk","measured_normalized","measured_turns",
           "max_counts","gravity_readings","rate_updates"]
    for name,x in result["groups"].items():
        for mode,t in x["trial"].items():
            a = x["tilt"][mode]
            values = [round(v,5) for k in ("issued","measured") for v in t[k]]
            yield [name,mode,t["n"],t["armed"],t["late"],a["prior"]["seen"],
                   round(a["onset"]["mae"],5),a["refinement"]["n"],round(a["estimate"]["mae"],5),
                   t["powers"],t["strict_powers"],*t["runs"],t["first"],t["total_hits"],*values,
                   t["max_travel"],t["gravity"],t["updates"]]


if __name__=="__main__":
    result = report()
    with (panel.ROOT/"summary.json").open("x") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    with (panel.ROOT/"results.csv").open("x",newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(table(result))
    print(result["cost"])
