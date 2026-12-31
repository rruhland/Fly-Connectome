"""Matched rejoin interventions. Native geometry and grading stay outside the player."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import json
import gzip
import sys
import numpy as np

from . import rally_action91_live as live,rival_random_witness as archive
from . import rival_symmetry_match as match,rival_floor_shadow as shadow

ROOT=Path("artifacts/cl2118_crosscourt")
PLAN=ROOT/"PROTOCOL.md"
TRAIN=ROOT/"development.json.gz"
GROUPS=(
    ("cl2017_rival_guarded",("earlier","next")),
    ("cl2028_rival_fresh",("carry",)),
    ("cl2063_rival_stride",("carry",)),
    ("cl2071_rival_renew",("carry",)),
    ("cl2077_rival_field",("carry","frozen","reference")),
    ("cl2095_rally_continuation",("carry","frozen")))
CHECK=(("cl2100_rally_random",("carry","frozen")),("cl2109_rally_boundary",("carry","frozen")))
CHOICES=("archive","later","immediate")


def write(path,files,**values):
    def convert(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x))
    content=json.dumps(dict(values,pins=match.pins(files)),separators=(",",":"),
                    allow_nan=False,default=convert).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(content,5,mtime=0) if path.suffix==".gz" else content+b"\n")


def read(path,files):
    data=json.loads(gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes())
    current=set(map(Path,data["pins"]))
    assert data["pins"]==match.pins(current)
    files.update(current|{path})
    return data


def cases(groups,files,seen):
    files.update([PLAN,Path(__file__),Path(archive.__file__),Path(shadow.__file__)])
    for name,keys in groups:
        folder=Path("artifacts")/name
        for label in keys:
            paths=[folder/f"{label}-{i}.json.gz" for i in range(48 if name.startswith("cl2109") else 24)]
            files.update(paths)
            stream=archive.examples(paths,folder/f"{label}.json",folder/f"cuts-{label}.npz",files)
            for (_,_,state),p,t,m,_ in stream:
                if not m["j"] or m["trial"].get("branch")!="rejoin":
                    continue
                f=m["r"]["choice"]["f"]
                obs=p["obs"][t-1:t+5]
                assert len(obs)==6 and match.check_start(p,m,t)>4
                heard=[x[1] for x in obs[1:]]
                old=p["actions"][t-1][:5]
                prefix=dict(f=f,x=heard,prev=obs[0][2][:5],last=old,q=obs[1][2][:5],ref=obs[1][3][:5])
                identity=sha256(json.dumps(prefix,allow_nan=False).encode()).hexdigest()
                if identity in seen:
                    continue
                seen.add(identity)
                desc=[name[2:6],label,m["i"],m["p"],m["j"]]
                event=p["placements"]["delivered"][m["j"]]
                row=dict(index=desc,public=prefix,key=identity,won=bool(event["near_landed"]),
                       hit=bool(event["near_contact"]),n=match.check_start(p,m,t))
                prior=np.zeros((46,5))
                tape=np.asarray(p["actions"][t:t+46])[:,:5]
                prior[:len(tape)]=tape
                yield row,state,prior


class Response:
    def __init__(self,model,limits,p,prior,late):
        self.actor=live.motor.Stroke(model.banks,model.eye,model.lag,model.body,limits,
                         p["f"],p["prev"],p["last"],late=late)
        self.p=p
        self.prior=prior
        self.read=[]

    def __call__(self,k,q,ref):
        if k>=46:
            return np.zeros(5)
        if k<=4:
            self.read.append([np.array(q[:5]),np.array(ref[:5])])
        return self.actor.step(self.p["x"][k] if k<=4 else None,q,ref,
                               self.prior[k] if k<4 and self.actor.late else None)

    def memory(self,skill):
        info=[]
        for k,a,side,z in self.actor.reads:
            bank=skill.banks[int(self.actor.front)]
            info.append(dict(k=k,address=a,side=side,z=z,cost=live.estimate(bank,a)))
        return dict(read=self.read,front=self.actor.front,info=info)


def report(record,n):
    g=record["grades"]
    end=min(n,len(record["q"]))
    return dict(won=g[0]["win"],hit=g[0]["hit"],stable=all(q["win"] for q in g),
          grades=g,travel=record["tape"][:end],q=record["q"][:end],**record.get("context",{}))


def develop():
    t=process_time()
    files=set()
    model=live.load(files)
    rows=[]
    prev=None
    seen=set()
    with match.native(files) as court:
        for row,state,prior in cases(GROUPS,files,seen):
            cases_={k:Response(model,court.limits,row["public"],prior,k=="later") for k in CHOICES[1:]}
            result=court.run(state,dict(archive=match.env.fixed(prior),**cases_))
            first=result["archive"]
            grade=first["grades"][0]
            assert (grade["hit"],grade["win"])==(row["hit"],row["won"]),row["index"]
            np.testing.assert_array_equal(first["tape"][:4],result["later"]["tape"][:4])
            np.testing.assert_array_equal(first["q"][:5],result["later"]["q"][:5])
            for key,r in cases_.items():
                result[key]["context"]=r.memory(model)
            row["options"]={k:report(v,row["n"]) for k,v in result.items()}
            rows.append(row)
            if not (len(rows)%20):
                print(len(rows),row["index"],[sum(s["options"][k]["won"] for s in rows)
                          for k in CHOICES],round(process_time()-t,2),flush=True)
        limits=court.limits
    print("total",len(rows),[sum(s["options"][k]["won"] for s in rows) for k in CHOICES],
          round(process_time()-t,2),flush=True)
    write(TRAIN,files,rows=rows,limits=limits,cpu=process_time()-t)


if __name__=="__main__":
    sys.setrecursionlimit(7900)
    develop()
