"""Decompose the vertical gap at the native encounter without fitting or changing control."""
from collections import defaultdict
from pathlib import Path
from time import process_time
import numpy as np

from . import rally_contact94 as eye
from . import match_skill126_live as player
from .match_skill126_cases import ROOT,live,archive,read,write


def track(row, files, cache):
    tag,role,i,p,j = row["index"]
    src, = ROOT.parent.glob(f"cl{tag}_*/{role}-{i}.json.gz")
    files.add(src)
    if src not in cache:
        cache[src] = archive.read(src)["game"]
    for point,k,leg,m,offset,_,_ in archive.windows(cache[src]):
        if k==p and leg==j:
            t = m["tick"]-offset
            return [o[1] for o in point["obs"][t:t+46]]
    raise ValueError(row["index"])


def output(g):
    return dict(won=g["win"],hit=g["hit"],seconds=g["approach"][0],
                exit=g["exit"][2:5],radius_mm=1000.*g["exit"][8] if g["hit"] else None)


def diagnose(row, prior, skill, limits, files, cache):
    p = row["public"]
    results = row["options"]
    actual = results["new"]["grades"][0]
    old = results["old"]["grades"][0]
    difference = int(actual["win"])-int(old["win"])
    grade = np.asarray(actual["approach"])
    seconds = grade[0]
    f = np.array(p["f"])
    if row["mode"]=="rear":
        packets = track(row,files,cache)
        fresh = player.advance.cal.motor.renewed(packets)
        bank = skill.high[1]
        if fresh is not None:
            k,g = fresh
            if f[0]*g[0]>0. and abs(g[0])>=.055 and g[1]>=1.20 and player.advance.cal.motor.code(bank,g)[10]-k>=10.:
                f = g
                assert k < 60.*seconds
        z = player.advance.cal.motor.code(bank,f)
    else:
        performer = player.Revision(skill,prior,limits,p["f"],p["prev"],p["last"])
        ref = np.array(p["ref"])
        for k,x in enumerate(p["x"]):
            u = performer.step(x,results["new"]["q"][k],ref,results["old"]["tape"][k])
            ref = np.clip(ref+limits[0]*np.asarray(u),*limits[1:])
        assert performer.use
        f = np.array(performer.stroke.info["f"])
        z = np.array(performer.stroke.info["code"])
        z[10] += 60.*f[2]
    # Exact additive accounting at the observed encounter time. The model pose
    # continues the intended terminal velocity locally. It is not a new rollout.
    delta = 60.*seconds-z[10]
    ideal = eye.basis(prior.body,z[:5]+delta*z[5:10])[0,:3]
    target = eye.at(f,60.*seconds)
    terms = np.stack([target-ideal,grade[1:4]-target,ideal-grade[4:7]])*1000.
    gap = (grade[1:4]-grade[4:7])*1000.
    np.testing.assert_allclose(terms.sum(0),gap,rtol=0.,atol=1.e-9)
    return dict(index=row["index"],key=row["key"],mode=row["mode"],group=row["group"],
                delta=difference,old=output(old),new=output(actual),control=output(results["control"]["grades"][0]),
                expected=f,phase=delta,terms=terms,gap=gap,vertical=terms[:,2],q=grade[10:15])


def run():
    files = {Path(__file__),Path(eye.__file__)}
    read(ROOT/"summary.json",files)
    data = read(ROOT/"verified.json.gz",files)
    prior,skill = live.load(files),player.load(files)
    limits = np.load(player.timed.MODEL)["limits"]
    cache = {}
    rows = [diagnose(r, prior,skill,limits,files,cache) for r in data["rows"] if r["mode"]!="old"]
    sections = defaultdict(list)
    for row in rows:
        outcome = "save" if row["delta"]>0 else "loss" if row["delta"]<0 else "both" if row["new"]["won"] else "neither"
        sections["-".join([row["group"],row["mode"],outcome])].append(row)
        if row["group"]=="later" and row["delta"]:
            print(row["index"],row["delta"],row["mode"],"z",np.round(row["gap"][2],1),
                  np.round(row["vertical"],1),"dt",round(row["phase"],2))
    medians = {}
    for name,records in sorted(sections.items()):
        center = np.median([np.r_[r["gap"][2],r["vertical"],abs(r["phase"])] for r in records],axis=0)
        medians[name] = dict(n=len(records),vertical=center[:4],phase=center[4])
        print(name,len(records),np.round(center,2))
    write(ROOT/"diagnosis.json",files,rows=rows,medians=medians,cpu=process_time())


if __name__=="__main__":
    run()
