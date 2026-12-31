"""CL1992. Compact decision record and cross-checks on pinned histories."""
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import edge_return_report as report

ROOT = report.ROOT
read = report.compare.read


def numbers(metrics):
    return dict(n=metrics["n"],active=metrics["armed"],registered=metrics["registered"],
                late=metrics["late"],total=metrics["powers"],runs=metrics["runs"],
                total50=metrics["total50"],strict=metrics["strict"],
                median=metrics["median"],best=metrics["peak"])


def gatelist(panel,prior):
    focal = panel["scores"]["fitted"]
    old = prior["results"]["fitted"]["comparisons"]["curve"]
    metrics = focal["metrics"]
    against = focal["against"]
    transfers = {}
    for key in ("curve","guard"):
        a,b = metrics["sense"],metrics[key]
        v = against[key]
        transfers[key] = dict(gain=a["powers"]>b["powers"],
                              triple_gain=a["runs"][2]>=b["runs"][2]+10,
                              stable_total=v["powers"]["omit_best"]>0,
                              stable_triples=v["runs"][2]["omit_best"]>0,
                              openings=a["runs"][0]>=.95*b["runs"][0],
                              pairs=a["runs"][1]>=.95*b["runs"][1])
    weak = panel["scores"]["weak"]["metrics"]
    transfers["weak"] = weak["sense"]["runs"][0]>=weak["guard"]["runs"][0]-3
    transfers["recovered"] = old["missing"]["current45"]>old["displaced"]["n"]
    for key in ("freeze","static","tilt"):
        transfers[key] = dict(gain=against[key]["powers"]["change"]>0,
                              triples=against[key]["runs"][2]["change"]>0)
    return transfers


def summarize(panel):
    sections = {}
    for k,v in panel["scores"].items():
        sections[k] = {role:numbers(m) for role,m in v["metrics"].items()}
    return sections


def chronology(groups):
    counts = report.compare.tally(groups)
    return dict(first=np.bincount(counts[:,0],minlength=9).tolist(),
                histogram=np.bincount(counts.ravel(),minlength=9).tolist(),
                by_drop=[dict(total=int(row.sum()),runs=[int((row>=j).sum())
                                 for j in (1,2,3,4,8)]) for row in counts.T])


def cost():
    paths = [ROOT/f"{k}.npz" for k in ("sweep","fit-all-199203","fit-tilt-199203","pilot206")]
    check = {p.stem:float(np.load(p)["cpu"]) for p in paths}
    for name in ("practice","pilot","guard","evidence","paired","roll"):
        p = ROOT/f"{name}.json.gz"
        paths.append(p)
        check[name] = read(p)["cpu"]
    return check,paths


def main():
    start = process_time()
    cpu,paths = cost()
    summary,groups = {},{}
    for name in report.score.STUDIES:
        a,b = [ROOT/f"{name}-{k}.json.gz" for k in ("report","crossings")]
        paths.extend([a,b,ROOT/f"{name}.json.gz"])
        panel = read(a)
        crossing = read(b)
        cpu[name] = panel["cpu"]
        cpu[name+"-report"] = panel["report_cpu"]
        cpu[name+"-crossings"] = crossing["cpu"]
        summary[name] = summarize(panel)
        if name=="earlier":
            prior = crossing
        if name=="steady":
            steady = panel
        data = read(paths[-1])
        current = {}
        for label,ix in report.select(data):
            if label not in ("all","fitted"):
                continue
            current[label] = {mode:chronology([g[i] for i in ix]) for mode,g in data["games"].items()}
        groups[name] = current
        del data
    paths.extend([Path(__file__),Path(report.__file__),report.score.LOCK])
    gates = gatelist(steady,prior)
    digest = {str(path.resolve().relative_to(Path.cwd())):report.score.digest(path) for path in paths}
    cpu["summary"] = process_time()-start
    result = dict(gates=gates,results=summary,chronology=groups,cpu=cpu,total_cpu=sum(cpu.values()),pins=digest)
    with (ROOT/"summary.json").open("x") as stream:
        json.dump(result,stream,allow_nan=False,indent=1)
    print(gates,round(result["total_cpu"],2),flush=True)


if __name__=="__main__":
    main()
