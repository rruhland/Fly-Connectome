"""CL2020. Exact sequences and reissued measurements on the developmental pilot."""
from time import process_time
import numpy as np
from .joint_reserve_fit import ROOT, archive
from . import small_wave_report as old


def subset(record, weak):
    roster = record["roster"]
    mask = [i for i,label in enumerate(roster["groups"]) if (label in ("weak","slow_weak"))==weak]
    games = {k:[g[i] for i in mask] for k,g in record["games"].items()}
    spec = {k:[v[i] for i in mask] for k,v in roster.items() if k!="seed"}
    return old.report("weak",spec,games)


def summary(record):
    panels = {k:subset(record,k=="weak") for k in ("weak","other")}
    for name,p in panels.items():
        for group in ("all","-1","0","1"):
            x = p["groups"][group]["after"]
            for k,s in x["scores"].items():
                print(name,group,k,s["armed"],s["powers"],s["runs"],s["strict"],
                      np.round(s["measured"],2),round(s["hold"]["face"]["length"]["mean"],2))
        print(name,p["groups"]["all"]["after"]["differences"]["initial-prior"]["power"])
    return panels


if __name__=="__main__":
    t0 = process_time()
    results = summary(archive.load(ROOT/"pilot.json.gz"))
    archive.save(ROOT/"pilot-report.json.gz",dict(panels=results,cpu=process_time()-t0))
