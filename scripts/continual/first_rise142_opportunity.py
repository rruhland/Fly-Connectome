"""Can the registration and simulated body produce even one early powered touch?"""
from collections import Counter
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import first_rise142_score as study, first_rise142_direct as direct
from .first_rise142_score import ROOT, panel, score, verifier, delivery

PLAN = ROOT/"OPPORTUNITY.md"
RESULT = ROOT/"opportunity.json"


def probe():
    data = json.loads(direct.DIAGNOSTIC.read_bytes())
    assert data["pins"]==delivery.pins(map(Path,data["pins"]))
    values = [r["moving"] for r in data["direct"]]
    k = int(np.argmax(values))
    assert k>0
    generator = np.random.default_rng(2142)
    return k,generator.normal(0.,1.,(16,direct.W))[k-1]


def run():
    t = process_time()
    players,params,prior,pins = panel.materials()
    selected,w = probe()
    models = (*players[:2],w)
    files = {PLAN,Path(__file__),Path(study.__file__),Path(verifier.__file__),direct.DIAGNOSTIC}
    stats,control,records = {},{},{}
    costs = Counter()
    for name in panel.HISTORY:
        path = ROOT/f"{name}.json"
        files.add(path)
        reference = json.loads(path.read_bytes())
        rows = []
        records[name] = []
        for i in range(panel.PANELS[name]):
            p,cam,cfg = panel.room(name,i)
            player = panel.Skill("direct",models,prior)
            history = [0.]*9+[0]
            for j,x in enumerate(p):
                row,lesson = panel.earlier.one(x,cam(j),j,cfg[j],player,params)
                attempt = verifier.reader.parse(row["record"])
                data = verifier.verify.recover(x,cfg[j],j,row,attempt)
                old = history
                history = verifier.reissue("direct",models,prior,history,lesson,row,attempt)
                costs["reads"] += len(attempt.steps)
                costs["paths"] += 1
                assert max(map(abs,np.array(data["receipts"]).ravel()),default=0.)<=34
                records[name].append([row,lesson])
                issue = next((z["ack"] for z in row["record"]["exchanges"] if any(z["request"])),None)
                changed = next((z["sampled"] for z in row["record"]["exchanges"]
                                if z["q"][:5]!=row["record"]["home"]),None)
                rows.append(dict(i=i,j=j,changed=changed,issue=issue,cue=lesson["cue"],updated=history!=old,
                                 **data,**{a:b for a,b in row.items() if a!="record"}))
        first = study.first(rows)
        assert first["events"]==reference["first"]["carry"]["events"]
        stats[name] = dict(stats=score.summary(rows),first=first)
        options = [reference["stats"][k]["sequence"] for k in study.MAIN]
        trial = stats[name]["stats"]["sequence"]
        control[name] = score.quality([max(x) for x in zip(*options,trial,strict=True)])
        print(name,first,score.quality(trial),flush=True)
    doc = dict(pins=pins,results=records)
    payload = json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    path = ROOT/"probe.json.gz"
    if path.exists():
        assert gzip.decompress(path.read_bytes())==payload
    else:
        path.write_bytes(gzip.compress(payload,compresslevel=4,mtime=0))
    report = dict(probe=selected,grades=stats,union=control,checks=costs,cpu=process_time()-t,
                  pins=delivery.pins(files|{path}))
    text = json.dumps(report,sort_keys=True,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"
    if RESULT.exists():
        old = json.loads(RESULT.read_bytes())
        old["cpu"] = report["cpu"]
        assert old==json.loads(text)
    else:
        RESULT.write_text(text)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
