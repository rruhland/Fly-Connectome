"""CL2138. Chronological public views, arm preparation and ball crossing measurements."""
from pathlib import Path
from time import process_time
import json
from hashlib import sha256
import sys
import numpy as np
from . import arrival_clock as optical,rival_rgb_fit as previous
from .shared_reach138_cases import ROOT,PLAN,prior,write,read

PRACTICE = ROOT/"observations.json.gz"
GROUPS = prior.PRACTICE+prior.FIRST+prior.DEV


def exchange(groups,files,seen):
    files.update({Path(__file__),PLAN,Path(prior.__file__),Path(optical.__file__),Path(previous.__file__),
                  Path(prior.archive.__file__),Path(prior.match.__file__),Path(write.__code__.co_filename),
                  Path(prior.archive.read.__code__.co_filename),Path(prior.archive.earlier.digest.__code__.co_filename)})
    for name,roles in groups:
        place = Path("artifacts")/name
        for role in roles:
            paths = [place/f"{role}-{i}.json.gz" for i in range(48 if name.startswith("cl2109") else 24)]
            files.update(paths)
            records = prior.archive.examples(paths,place/f"{role}.json",place/f"cuts-{role}.npz",files)
            last = None
            for (_,start,state),p,t,m,_ in records:
                if not m["j"]:
                    continue
                if last!=m["i"]:
                    g = prior.archive.read(paths[m["i"]])["game"]
                    images = {i:v for i,v in g["samples"]}
                    last = m["i"]
                obs = p["obs"]
                b,n = m["start"],prior.match.check_start(p,m,t)
                x = [o[1] for o in obs[t:t+46]]
                cue = m["r"]["choice"]["f"]
                view = dict(f=cue,x=x[:5],prev=obs[t-1][2][:5],last=p["actions"][t-1][:5],
                            q=obs[t][2][:5],ref=obs[t][3][:5])
                key = sha256(json.dumps(view,allow_nan=False).encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                index = [name[2:6],role,m["i"],m["p"],m["j"]]
                event = p["placements"]["delivered"][m["j"]]
                history = obs[b-4:t]
                overhead = [images.get(i+m["offset"]) for i in range(b-4,b+1)]
                old = m["trial"]["guess"]
                later = optical.measurement(x)
                reference = np.array([o[3][:5] for o in obs[b:t+5]])
                q = np.array([o[2][:5] for o in obs[b:t+5]])
                tape = np.zeros((46,5))
                u = p["actions"][t:t+46]
                tape[:len(u)] = np.asarray(u)[:,:5]
                public = dict(visible=[o[1] for o in history],receipt=[o[0] for o in history],
                              overhead=overhead,prev=obs[b-1][2][:5],last=p["actions"][b-1][:5],
                              f=cue,post=x)
                row = dict(index=index,key=key,branch=m["trial"].get("branch","wait"),
                           pre=t-b,n=n,won=bool(event["near_landed"]),hit=bool(event["near_contact"]),
                           estimate=old,measured=later[1] if later is not None else None,public=public,
                           q=q,ref=reference,earlier=np.array(p["actions"][b:t])[:,:5],tape=tape)
                yield row,start,state


def run():
    files,rows = set(),[]
    for row,_,_ in exchange(GROUPS,files,set()):
        if row["index"][0] in ("2077","2095") and row["index"][1]!="carry":
            continue
        rows.append(row)
    for name in sorted(set(r["index"][0] for r in rows)):
        pool = [s for s in rows if s["index"][0]==name]
        print(name,len(pool),sum(s["won"] for s in pool),sum(s["measured"] is not None for s in pool))
    print(len(rows),process_time(),flush=True)
    write(PRACTICE,files,rows=rows,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
