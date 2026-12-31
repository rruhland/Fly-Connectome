"""CL1979. First differences and motion from complete, sequential match histories."""
import json
from pathlib import Path
import sys

from . import rival_combined_native as job, rival_games_score as score
from .rival_combined_native import ROOT,path,read,policy,game,pins,cpu,earlier,guard

OUT=ROOT/"summary.json"


def run():
    sys.setrecursionlimit(7400)
    from . import intercept_games as study
    t0=cpu()
    deck,practice,refs=earlier.roster()
    files=set(map(Path,refs))
    files.update([Path(__file__),*[Path(m.__file__) for m in (score,score.stats,score.stats.audit,
                         score.stats.audit.audit,score.stats.audit.timing,score.calibrate,job.witness,
                         job.witness.check,score.audit)]])
    matches={"original":[],"early":[]}
    for i in range(24):
        for name,p in (("original",earlier.path("original",i)),("early",game.ROOT/f"early-{i}.json.gz")):
            matches[name].append(read(p)["game"])
            files.add(p)
    costs={}
    with study.context(),guard.supported() as missing:
        for role in job.VARIANTS:
            state=earlier.player("original",practice)
            inputs=set(map(Path,refs))
            models=job.library(inputs,role)
            files.update(inputs)
            lock=pins(inputs)
            archive=ROOT/f"{role}.json"
            reissue=json.loads(archive.read_bytes())
            files.add(archive)
            assert all(earlier.digest(k)==v for k,v in reissue["pins"].items())
            group=matches[role]=[]
            times=costs[role]=dict(replay=reissue["cpu"],play=0.,unsupported=0,images=0)
            for i,(card,proof) in enumerate(zip(deck["assessment"],reissue["rows"],strict=True)):
                files.add(path(role,i))
                d=read(path(role,i))
                assert (i,role,d["before"])==(d["i"],d["role"],earlier.state(state,"original"))
                assert d["pins"]==lock and d["game"]["points"][0]["card"]==card
                a=policy.Controller(state,models)
                a.begin((-1,1)[i%2])
                prior=len(missing)
                g=d["game"]
                game.issue(a,g)
                assert earlier.state(state,"original")==d["after"] and d["absent"]==missing[prior:]
                assert (i,g["returns"],len(g["samples"]))==(proof["i"],proof["score"],proof["images"])
                job.witness.check.check_points(g,proof["points"])
                times["play"]+=d["cpu"]
                times["unsupported"]+=len(d["absent"])
                times["images"]+=len(g["samples"])
                group.append(g)
        table={k:score.summary(g) for k,g in matches.items()}
        for role,s in table.items():
            print(role,s["scores"],s["total"],s["median"],s["above_two"],s["branches"],flush=True)
        changes={a+"_"+b:score.compare(matches[a],matches[b]) for a in job.VARIANTS
                 for b in ("original","early")}
        for k,c in changes.items():
            print(k,{a:v for a,v in c.items() if a!="rows"})
    with OUT.open("x") as f:
        json.dump(dict(data=table,pair=changes,cost=costs,cpu=cpu()-t0,pins=pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
