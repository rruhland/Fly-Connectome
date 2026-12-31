"""CL1999. Separate native scores from a conservative full-motion diagnostic."""
import json
from pathlib import Path
from statistics import median
from time import process_time
from hashlib import sha256

from . import rival_clearance as shadow

ROOT=shadow.ROOT


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def grade(scores):
    return dict(scores=scores,total=sum(scores),median=median(scores),zeros=scores.count(0),
                past_two=sum(x>2 for x in scores),ten=sum(x>=10 for x in scores))


def checked(path,n,files):
    archive=json.loads(path.read_bytes())
    for p,value in archive["pins"].items():
        if digest(p)!=value:
            raise ValueError("Input differs: "+str(p))
    files.update(map(Path,archive["pins"]))
    files.add(path)
    rows=archive["rows"]
    if [r["i"] for r in rows]!=list(range(n)):
        raise ValueError("Missing or out-of-order matches")
    return summary(rows),archive.get("cpu")


def summary(rows):
    native,clear,problems=[],[],[]
    ticks=points=0
    closest={}
    limits=[]
    for r in rows:
        count=0
        stop=None
        mm=25.
        for serve,p in enumerate(r["points"]):
            ticks+=p["n"]
            points+=1
            assert p["n"]>1 and count<=p["scored"]
            for name,(distance,t) in p["nearest"].items():
                assert 0<=t<p["n"]
                mm=min(mm,distance*1000)
                if name not in closest or distance<closest[name]["distance"]:
                    closest[name]=dict(distance=distance,i=r["i"],serve=serve,t=t)
            for item in p["overlap"]:
                assert 0<=item["start"]<=item["end"]<p["n"]
                assert p["nearest"][item["pair"]][0]<=item["minimum"]<0.
                before=count+item["credits_before"]
                assert count<=before<=p["scored"]
                if stop is None:
                    stop=before
                problems.append(dict(i=r["i"],serve=serve,score_at_start=before,**item))
            count=p["scored"]
        assert bool(mm<0)==(stop is not None)
        native.append(count)
        clear.append(count if stop is None else stop)
        limits.append(mm)
    return dict(native=grade(native),before_first=grade(clear),ticks=ticks,serves=points,
                overlaps=problems,games_affected=sum(v<0. for v in limits),
                closest_by_pair=closest,minimum_mm_capped_at_25=limits)


def run():
    t0=process_time()
    files={Path(__file__)}
    panels={}
    for role in shadow.PANELS:
        row,cpu=checked(ROOT/(role+".json"),24,files)
        panels[role]=dict(**row,cpu=cpu)
        print(role,row["native"],row["before_first"],row["ticks"],row["serves"],
              row["games_affected"],min(row["minimum_mm_capped_at_25"]),flush=True)
    entries={str(p):digest(p) for p in sorted(files)}
    with (ROOT/"summary.json").open("x") as out:
        json.dump(dict(panels=panels,pins=entries,cpu=process_time()-t0),out,indent=2,
                  allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    run()
