"""CL1889 post hoc. Look for repeated preparations and effects of missing measurements."""
from hashlib import sha256
import gzip
import json
from math import dist
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl1889_setup_generalization")
AUDIT = ROOT/"AUDIT.md"
RESULT = ROOT/"results.json.gz"
LOCK = "addda728b8869f6203fc7eca2aa55eb286f35ed2eb71bbaa0ddb666553f930e8"
COUNT = 360./4096.


def retrieve(cue, history):
    """The only values stored are completed optical measurements."""
    issued, encoder, response = cue
    exact, near, closest, count = [], [], [], []
    for (u, q, r), y in history:
        if np.array_equal(issued, u) and np.array_equal(encoder, q):
            exact.append(y)
        if np.mean(abs(q-encoder)) <= COUNT:
            count.append(y)
        delta = dist(response, r)
        if delta <= .18:
            near.append(y)
            closest.append((delta,y))
    def latest(obs):
        return obs[-1] if obs else 0.
    return dict(exact=latest(exact), latest_match=latest(near), one_count=latest(count),
                nearest=min(reversed(closest), key=lambda v:v[0])[1] if closest else 0.)


def analyze(rows, films):
    outcomes = []
    for row, film in zip(rows, films, strict=True):
        if row["slot"] == 0:
            history = []
        if not row["active"]:
            continue
        prep = film["prefix"]["prep"]
        assert len(prep)==60 and row["seed"]==film["seed"]
        cue = (*(np.array([p[k][1:4] for p in prep]) for k in ("issued","encoder")), row["response"])
        estimates = retrieve(cue, history)
        estimates.update(row["forecast"]["speed"])
        if row["slot"]:
            hits = film["contacts"]
            outcomes.append(dict(seed=row["seed"], pred=estimates, optical=row["target"],
                                 outgoing=1000.*hits[0]["outgoing"][1] if hits else None))
        if row["target"] is not None:
            history.append((cue,row["target"]))
    def summarize(name):
        pairs = [r for r in outcomes if r[name] is not None]
        errors = {k:[r["pred"][k]-r[name] for r in pairs] for k in pairs[0]["pred"]}
        return dict(n=len(pairs), mae={k:np.mean(np.abs(v)) for k,v in errors.items()},
                    support={k:sum(r["pred"][k]!=0. for r in pairs) for k in errors})
    return dict(rows=outcomes, optical=summarize("optical"), outgoing=summarize("outgoing"))


def authority(actions):
    matched = [r for r in actions if r["start"] is not None and
               all(len(r[k]["hits"])>1 and r[k]["hits"][1][3]>0 for k in ("base","carry"))]
    diff = 1000.*np.array([np.subtract(r["carry"]["hits"][1][:3],r["base"]["hits"][1][:3])
                           for r in matched])
    return dict(n=len(matched), delta=diff, mean=diff.mean(0), improved=sum(diff[:,2]<-1.e-6),
                worse=sum(diff[:,2]>1.e-6), closer_mm=sum(diff[:,2]<=-1.), farther_mm=sum(diff[:,2]>=1.),
                timing=[[r["seed"], r["base"]["floor"], r["carry"]["floor"]] for r in matched
                        if r["base"]["floor"] != r["carry"]["floor"]])


def main():
    assert sha256(AUDIT.read_bytes()).hexdigest()==LOCK
    d = json.loads(gzip.decompress(RESULT.read_bytes()))
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in [AUDIT, RESULT, Path(__file__)]}
    films = {}
    for p, digest in d["pins"].items():
        if "/active-" in p and p.endswith(".json.gz"):
            raw = Path(p).read_bytes()
            assert sha256(raw).hexdigest()==digest
            film, = json.loads(gzip.decompress(raw))
            films[film["seed"]] = film
    groups = {k:analyze(rows,[films[r["seed"]] for r in rows])
              for k,rows in d["groups"].items() if k in ("visible","hidden","natural")}
    out = dict(groups=groups, authority=authority(d["actions"]), pins=pins, cpu=process_time())
    with (ROOT/"audit.json").open("x") as stream:
        json.dump(out, stream, allow_nan=False, default=lambda x:x.tolist())
        stream.write("\n")


if __name__ == "__main__":
    main()
