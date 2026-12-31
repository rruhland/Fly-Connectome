"""Summarize each installation hypothesis separately. No operation on a device."""
from pathlib import Path
from time import process_time
import json
from statistics import median

from . import desk_stress49_reissue as audit, response_rate39_report as prior
from .desk_stress49_reissue import ROOT, ROLES, PANELS, delivery
from .response_rate39_report import base


def counts(rows):
    d=base.grade(rows,True)
    d["small"]=[sum(r["small"] for r in rows),
                *(sum(r["small"]>=v for r in rows) for v in base.REACH)]
    active=[r for r in rows if r["active"]]
    if not active:
        return d
    d["vs_old_start_ms"]=median(1000*(r["start"]/30-r["delay"]) for r in active)
    d["contacts"]=[]
    for k in (0,1):
        s=[r for r in active if k<len(r["clearance"])]
        if s:
            d["contacts"].append(dict(n=len(s),
                after_start_ms=median(1000*(r["hits"][k][3]-r["start"]/30) for r in s),
                lift_mm_s=median(1000*r["hits"][k][0] for r in s),
                rise_mm=median(1000*r["hits"][k][1] for r in s),
                simultaneous_mm=median(1000*r["clearance"][k][1] for r in s)))
    return d


def compare(a,b):
    data=prior.contrast(a,b)
    for key in base.METRICS:
        m=data[key]
        m["room_pairs"]=m["room_pairs"][:audit.job.N]
        assert sum(m["room_pairs"])==m["pairs"]
    return data


def check(a,b,c):
    return dict(more_pairs=c["combined"]["omitted"]>0,
                openings=a["combined"][1]>=b["combined"][1],
                triples=a["combined"][3]>=b["combined"][3],
                higher_pairs=a["combined50"][2]>=b["combined50"][2],
                turns=a["measured"][3]<=1.05*b["measured"][3],
                jerk=a["measured"][2]<=1.05*b["measured"][2],
                travel=a["coast"]<=1.05*b["coast"])


def summarize(panel,files):
    path=ROOT/(panel+".json.gz")
    files.add(path)
    verified=delivery.read(path)
    history={k:[] for k in ROLES}
    rooms={}
    cpu=verified["cpu"]
    for i in range(audit.job.N):
        p=ROOT/f"{panel}-{i}.json.gz"
        files.add(p)
        data=delivery.read(p)
        cpu+=data["cpu"]
        grades={}
        for k in ROLES:
            rows=[]
            for j,step in enumerate(data["histories"][k]):
                r=dict(data["rows"][step["row"]],before=step["before"],after=step["after"],applied=None)
                assert i==r["i"] and j==r["j"]
                for m,h in [("combined",.045),("combined50",.05),("small",.025)]:
                    assert base.score.streak(r["hits"][:len(r["clearance"])],r["clearance"],h)==r[m]
                rows.append(r)
            history[k].extend(rows)
            grades[k]=counts(rows)
        rooms[data["model"]]=grades
    a={k:counts(v) for k,v in history.items()}
    phases={t:{k:counts([r for r in v if (r["j"]==0)==(t=="first")])
            for k,v in history.items()} for t in ("first","later")}
    differences={k:compare(history["carry"],history[k]) for k in ROLES if k!="carry"}
    checks={k:check(a["carry"],a[k],v) for k,v in differences.items()}
    return dict(all=a,phases=phases,comparison=differences,rooms=rooms,cpu=cpu,
                checks=checks,reads=verified["checks"],distinct=verified["rows"],
                passes=all(all(checks[k].values()) for k in ("stock","frozen")))


def main():
    t=process_time()
    files={Path(__file__),*[Path(m.__file__) for m in (prior,audit,base,base.score,prior.timing)]}
    results={panel:summarize(panel,files) for panel in PANELS}
    cpu=process_time()-t+sum(d["cpu"] for d in results.values())
    print(cpu)
    for panel,r in results.items():
        print(panel, r["passes"], {k: d["combined"] for k,d in r["all"].items()})
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(results=results,passes=all(x["passes"] for x in results.values()),cpu=cpu,
                       pins=delivery.pins(files)),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
