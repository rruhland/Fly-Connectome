"""CL2105. Fit steering and drive changes to the two laterally separated arrivals."""
from pathlib import Path
import sys
import numpy as np
from unittest.mock import patch

from . import rally_depth105_margin as margin, rally_depth105_close_fit as prior
from .rally_depth105_close_fit import ROOT, fit, checked, save

OUT = ROOT/"margin.json.gz"


def run():
    from . import rival_symmetry_match as match
    files = {Path(__file__), Path(margin.__file__), ROOT/"MARGIN.md"}
    last = checked(prior.OUT, files)["runs"][-1]
    risk = checked(fit.DETAILS, files)
    eligible = {tuple(r["index"]) for r in risk["rows"] if r["prediction"] >= 44. and r["f"][2] > .48}
    cases = [r for r in fit.cases(files) if tuple(r["index"]) in eligible]
    original = np.r_[last["fields"][last["best"]],0.,0.]
    rng = np.random.default_rng(210503)
    width = np.array([.04,.04,.05,.04,.04,.03,.08,.07,.07,.03,.0,.0,.0,.015,.0,.16,.13])
    grid = np.tile(original,(25,1))
    grid[:,15] = np.repeat(np.linspace(0.,-.50,5),5)
    grid[:,16] = np.tile(np.linspace(-.03,.39,5),5)
    elite = grid
    runs = []
    with match.native(files) as court, patch.object(prior,"close",margin):
        for j in range(5):
            centers = elite[rng.integers(len(elite),size=100)]
            fields = np.vstack((original,elite,np.clip(centers+rng.normal(size=centers.shape)
                *width*(.64**j),-.70,.70)))
            results = prior.evaluate(court,match,cases,fields,(0.,))
            hits = np.array([[g[0]["win"] for g in row] for row in results]).all(0)
            assert hits[0]
            indices = np.flatnonzero(hits)
            all_results = prior.evaluate(court,match,cases,fields[indices],(0.,-2.,2.))
            rank = prior.order(all_results,fields[indices])
            best = rank[0]
            runs.append(dict(fields=fields, results=results, indices=indices,
                             checks=all_results, selected=best))
            print(j,len(indices),[[g["win"] for g in row[best]] for row in all_results],
                  [round(row[best][0]["exit"][8]*1000,1) for row in all_results],
                  round(match.env.cpu(),1),flush=True)
            elite = fields[indices[rank[:8]]]
        save(OUT,files,runs=runs,mode=elite[0],checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()
