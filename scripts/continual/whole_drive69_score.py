"""Reissue the receipts and score motion, powered runs and travel margin."""
from pathlib import Path
from time import process_time
import json
from unittest.mock import patch

import numpy as np
from . import whole_drive69_live as live, return_cycle65_score as audit
from . import return_cycle65_reach as reach
from .whole_drive69_live import current,ROOT,player
from .return_cycle65_score import prior,assessment,delivery


def check(scope,files):
    path=ROOT/(scope+".json.gz")
    files.add(path)
    data=delivery.read(path)
    with patch.multiple(audit.practice,read=live.load,role=live.role):
        n=audit.replay(data)
    groups=data["groups"]
    grades={phase:{k:audit.stats([r for r in rows if keep(r["j"])])
            for k,rows in groups.items()} for phase,keep in
            (("all",lambda j:True),("first",lambda j:j==0),("later",lambda j:j>0))}
    timing={k:reach.measure(rows) for k,rows in groups.items()}
    pairs={}
    for role in ("carry","previous"):
        comparisons=("start","older","previous_frozen") if role=="previous" else (
                    "start","older","previous","frozen","reset")
        a=grades["all"][role]
        results={}
        for k in comparisons:
            diff=prior.contrast(groups[role],groups[k])
            results[k]=dict(diff=diff,screen=assessment.check(a,grades["all"][k],diff))
        pairs[role]=results
        print(scope,role,n,a["combined"],timing[role][1]["at_shoulder_stop"],
              {k:r["diff"]["combined"]["omitted"] for k,r in results.items()},flush=True)
    return dict(grades=grades,reach=timing,pairs=pairs,reads=n,cpu=data["cpu"])


def run():
    t=process_time()
    files={current.OUT,Path(__file__),*[Path(m.__file__) for m in (
        live,player,current,audit,audit.audit,prior,assessment,reach,audit.base,prior.timing)]}
    a=json.loads(current.OUT.read_bytes())
    assert delivery.pins(map(Path,a["pins"]))==a["pins"]
    data={k:check(k,files) for k in ("proxy-same","shift")}
    cost=a["cpu"]+sum(r["cpu"] for r in data.values())+process_time()-t
    print("CPU",cost)
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(data=data,cpu=cost,pins=delivery.pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()
