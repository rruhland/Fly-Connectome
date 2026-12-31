"""CL2133. Public training examples and sealed cue cuts for local native comparisons."""
from pathlib import Path
import json
from hashlib import sha256
from time import process_time
import sys
import numpy as np

from .crosscourt118_cases import GROUPS, CHECK, read, write, match, archive, live

ROOT = Path("artifacts/cl2133_long_rally")
PLAN = ROOT/"PROTOCOL.md"
TRAIN = ROOT/"practice.json.gz"
PRACTICE = GROUPS[:4]
FIRST = (("cl2095_rally_continuation",("carry",)),)
DEV = (("cl2077_rival_field",("carry","frozen")), ("cl2095_rally_continuation",("frozen",)))
K = live.motor.K


def cases(groups, files, seen):
    files.update([PLAN, Path(__file__), Path(archive.__file__), Path(match.__file__),
                  Path(read.__code__.co_filename),Path(match.pins.__code__.co_filename),
                  Path(archive.read.__code__.co_filename),Path(archive.earlier.digest.__code__.co_filename)])
    for name, roles in groups:
        root = Path("artifacts")/name
        for role in roles:
            paths = [root/f"{role}-{i}.json.gz" for i in range(48 if name.startswith("cl2109") else 24)]
            files.update(paths)
            records = archive.examples(paths,root/f"{role}.json",root/f"cuts-{role}.npz",files)
            for (_,_,state),p,t,m,_ in records:
                if not m["j"]:
                    continue
                n = match.check_start(p,m,t)
                assert n>K, (name,role,m["i"],m["j"])
                obs = p["obs"][t:t+46]
                a = p["actions"][t-1:t+46]
                public = dict(f=m["r"]["choice"]["f"], x=[o[1] for o in obs[:K+1]],
                              prev=p["obs"][t-1][2][:5],last=a[0][:5],
                              q=obs[0][2][:5],ref=obs[0][3][:5])
                digest = sha256(json.dumps(public,allow_nan=False).encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                tape = np.zeros((46,5))
                tape[:len(a)-1] = np.asarray(a[1:])[:,:5]
                g = p["placements"]["delivered"][m["j"]]
                row = dict(index=[name[2:6],role,m["i"],m["p"],m["j"]],
                           branch=m["trial"].get("branch","wait"),public=public,n=n,key=digest,
                           won=bool(g["near_landed"]),hit=bool(g["near_contact"]))
                yield row,state,tape,obs


def run():
    files,seen,rows = set(),set(),[]
    prior = live.load(files)
    vision = live.motor.vision
    for row,_,tape,obs in cases(PRACTICE,files,seen):
        f = row["public"]["f"]
        x = [o[1] for o in obs]
        key = vision.glimpse(f,x[:K+1])
        predicted = f if key is None else prior.eye.predict(key)
        measured = vision.transit.cam.measurement(x)
        row.update(predicted=predicted, q=[o[2][:5] for o in obs], ref=[o[3][:5] for o in obs],
                   prior=tape[:row["n"]],x=x,measured=None if measured is None else measured[1])
        rows.append(row)
    for branch in sorted(set(s["branch"] for s in rows)):
        pool = [s for s in rows if s["branch"]==branch]
        print(branch,len(pool),sum(s["won"] for s in pool))
    print("practice",len(rows),process_time())
    write(TRAIN,files,rows=rows,cpu=process_time())


if __name__ == "__main__":
    sys.setrecursionlimit(8000)
    run()
