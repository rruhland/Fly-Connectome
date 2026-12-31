"""Timing and onset effect apart from learning at the same observation."""
from collections import Counter
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import first_rise142_verify as verifier, clock_power132_score as score
from .first_rise142_verify import panel,shadow,verify
from .first_rise142_panel import ROOT,delivery,stage

MAIN = ("carry","old","turn","old_turn","direct")


def first(rows):
    available = [r for r in rows if r["impacts"]]
    hits = [r["impacts"][0] for r in available]
    def lead(key):
        return stage.summarize([None if r[key] is None else r["impacts"][0][0]-r[key] for r in available])
    def quant(j):
        return np.quantile([a[j]*1000. for a in hits],[.1,.5,.9]).tolist() if hits else None
    return dict(events=Counter(r["cue"][1] if r["cue"] else "inactive" for r in rows),
                measured=len(hits),onset=lead("start"),issue=lead("issue"),encoder=lead("changed"),
                speed_mm_s=quant(1),height_mm=quant(2),moving=sum(v>.05 for t,v,h in hits),
                powered=sum(v>.05 and h>=.045 for t,v,h in hits))


def contrast(a,b):
    data = np.array([[r["power"] for r in rows] for rows in (a,b)])
    effect = {}
    for k in (1,2,3,4,8):
        x,y = data>=k
        diff = x.astype(int)-y.astype(int)
        by = diff.reshape(-1,8)
        effect[str(k)] = dict(gain=int((diff>0).sum()),loss=int((diff<0).sum()),
                              initial=int(by[:,0].sum()),later=int(by[:,1:].sum()),
                              omit=int(diff.sum()-by.sum(1).max()))
    return dict(power=effect,identical=sum(x["idx"]==y["idx"] for x,y in zip(a,b,strict=True)),
                onset=sum(x["start"]==y["start"] for x,y in zip(a,b,strict=True)))


def evaluate(name):
    t = process_time()
    files = {Path(__file__),Path(verifier.__file__),Path(verify.__file__),Path(score.__file__),
             Path(shadow.__file__),Path(verify.build.__file__),verify.build.ACQUIRED,
             verify.build.PRIOR,Path(score.align.__code__.co_filename)}
    costs = Counter()
    rows = {k:[] for k in panel.roles(name)}
    cpu = 0.
    for i in range(panel.PANELS[name]):
        data,checks,gen = verifier.read(name,i,files)
        costs.update(checks)
        cpu += gen
        for k in rows:
            rows[k].extend(data[k])
        print(name,i,round(process_time()-t,2),costs["reads"],flush=True)
    stats = {k:score.summary(v) for k,v in rows.items()}
    if name in panel.earlier.PANELS:
        path = panel.earlier.ROOT/(name+".json")
        prior = json.loads(path.read_bytes())["stats"]["original"]
        files.add(path)
        assert prior==stats["old_turn"]
        for i in range(panel.PANELS[name]):
            files.add(panel.earlier.path(name,i))
    movement = {k:first(v) for k,v in rows.items()}
    effects = {k:contrast(rows["carry"],v) for k,v in rows.items() if k!="carry"}
    base = {k:contrast(rows[k],rows["old_turn"]) for k in rows if k!="old_turn"}
    same = {k:score.relative(rows["carry"],rows[k])
            for k in ("reset","old","direct","no_hidden","old_carry","frozen") if k in rows}
    same["turn_vs_old"] = score.relative(rows["turn"],rows["old_turn"])
    assert same["reset"]["early"]==0
    choices = [max(x) for x in zip(*(stats[k]["sequence"] for k in MAIN),strict=True)]
    scope = score.quality(choices)
    for k,s in stats.items():
        early = movement[k]
        print(name,k,s["all"]["count"],early["powered"],early["onset"]["before"],
              s["motion"]["abrupt"],flush=True)
    doc = dict(generation=cpu,stats=stats,first=movement,main_vs=effects,vs_original=base,
               exact=same,union=scope,checks=costs,pins=delivery.pins(files),cpu=process_time()-t)
    output = ROOT/f"{name}.json"
    text = json.dumps(doc,sort_keys=True,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    if output.exists():
        old = json.loads(output.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old==json.loads(text)
    else:
        output.write_text(text)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for key in sys.argv[1:] or panel.PANELS:
        evaluate(key)
