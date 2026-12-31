"""CL2124. Summarize primary cuts and separate local continuation checks."""
from pathlib import Path
import sys
import numpy as np

from . import ascent_look124_score as score, ascent_look124_reply as reply
from . import rival_reply45_score as judge
from .ascent_look124_check import ROOT,checked,save,FILES


def lesson(r):
    before,after = [r["results"][k]["grades"][0] for k in ("held","drive")]
    def describe(g):
        a = g["approach"]
        n = np.array(a[7:10])
        gap = np.subtract(a[1:4],a[4:7])
        tangent = 1000.*(gap-n*(gap@n))
        return dict(gap=tangent.tolist(),radius=float(np.linalg.norm(tangent)),grade=g["win"])
    return dict(index=r["index"],held=describe(before),drive=describe(after),
                clearance={k:r["results"][k]["clearance"] for k in ("held","drive")})


def continuation(r):
    results = {}
    for j,label in enumerate(("stock","low","high")):
        name = "learned" if not j else label+"_learned"
        a,b = r["results"][label],r["results"][name]
        results[label] = dict(held=judge.extract(a),drive=judge.extract(b),
                  action=r["changes"][label],static=r["static"][j][1])
    return dict(index=r["index"],results=results)


def report():
    files = {Path(__file__),Path(score.__file__),Path(score.stats.__file__),Path(reply.__file__),
             Path(judge.__file__),Path(judge.metrics.__file__)}
    cuts = {}
    overhead = []
    for stage,path in FILES.items():
        source = checked(path,files)
        overhead.append(source["cpu"])
        rows = source["rows"]
        stats = score.study(rows)
        stats["changes"] = [lesson(r) for r in rows if r["change"] is not None]
        cuts[stage] = stats
    for path in (score.experiment.pilot.OUT,score.experiment.VALID):
        overhead.append(checked(path,files)["cpu"])
    pressure = {}
    for panel in reply.PANELS:
        path = ROOT/f"reply-{panel}.json.gz"
        data = checked(path,files)
        pressure[panel] = [continuation(r) for r in data["rows"]]
        overhead.append(data["cpu"])
    save(ROOT/"summary.json",files,cuts=cuts,reply=pressure,upstream_cpu=sum(overhead))


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    report()
