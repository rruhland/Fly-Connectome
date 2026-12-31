"""CL2105. Responsive native playback with the original donor history restored."""
from copy import deepcopy
from pathlib import Path
import sys

from .rally_depth105_archive import (live, LOCAL, RESPONSE, PROOF, audit, study, job,
                                     prior, io, native)

def respond():
    files = {Path(__file__),Path(study.__file__)}
    weights = live.load(files)
    data = io.checked(LOCAL,files)
    active = {r["index"][1] for r in data["rows"] if r["active"]}
    assert active == {11,13}
    rows = []
    with (prior.court("carry") as (_,practice,models,locked),
          prior.pressure.clearance.fast.enabled(), job.field.court(native.READY) as (env,capture),
          job.guard.supported() as missing, prior.speed.enabled(env,capture) as (camera,metrics)):
        files.update(map(Path,locked))
        a = study.player("prior",practice,weights)
        for i in range(max(active)+1):
            src = prior.ROOT/f"carry-{i}.json.gz"
            files.add(src)
            old = job.read(src)
            assert old["before"] == study.state(a)
            if i in active:
                p, = old["game"]["points"]
                def serve(j):
                    assert j == 0
                    return p["card"],p["shot"]
                candidate = deepcopy(a,memo={id(a.player.acquired):a.player.acquired})
                candidate.depth_memory = live.Memory(weights,False)
                row = study.run_start(env,camera,i,dict(prior=a,acquired=candidate),models,serve)
                check = row["records"]["prior"]["points"][0]
                for key in ("obs","actions","events","placements"):
                    if native.source.digest(check[key])!=native.source.digest(p[key]):
                        print("unmatched",key,len(check[key]),len(p[key]),flush=True)
                        for off,(x,y) in enumerate(zip(check[key],p[key])):
                            if native.source.digest(x)!=native.source.digest(y):
                                print(off,x,y,flush=True)
                                break
                        raise ValueError(key)
                print(i,[(k,v["win"],v["answered"]) for k,v in row["records"].items()],flush=True)
                rows.append(row)
            job.reissue(a,models,old)
    io.save(RESPONSE,files,rows=rows,missing=missing)


def proof():
    files = {Path(__file__),Path(audit.__file__)}
    rows = io.checked(RESPONSE,files)["rows"]
    def source(i,j):
        p = job.read(prior.ROOT/f"carry-{i}.json.gz")["game"]["points"][j]
        return p["card"],p["shot"]
    checks = audit.proof(rows,files,source)
    io.save(PROOF,files,results=checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    {"respond":respond,"proof":proof}[sys.argv[1]]()
