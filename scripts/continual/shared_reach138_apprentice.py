"""Practice both postures on historical sources with a withheld first prediction."""
from dataclasses import dataclass
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import shared_reach138_geometry as test, shared_reach138_belief as forecast
from .shared_reach138_flights import practice
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"apprentice.json.gz"


@dataclass
class Holdout:
    row: int
    labels: np.ndarray

    def predict(self,v,h):
        value = self.labels[self.row%len(self.labels)]
        self.row += 1
        return value


def estimates(rows):
    # Omit a whole source game each time, grouping them in 7 folds.
    groups = np.array([r["index"][2]%7 for r in rows])
    y = np.zeros((len(rows),6))
    for group in np.unique(groups):
        model = forecast.train([t for i,t in enumerate(rows) if groups[i]!=group])
        for k in np.flatnonzero(groups==group):
            p = rows[k]["public"]
            y[k] = model.predict(p["visible"],p["overhead"])
    return y


def run():
    files = {Path(__file__),Path(test.__file__),Path(forecast.__file__),Path(forecast.check.__file__)}
    rows = [r for r in practice(files) if forecast.acquired(r)]
    y = estimates(rows)
    print(len(rows),np.mean(abs(y-np.array([r["truth"] for r in rows])),axis=0),process_time(),flush=True)
    reader = Holdout(0,y)
    with prior.match.native(files) as court, patch.object(forecast,"load",lambda _:reader):
        pool = list(test.generate(files,rows,court,court.limits))
        assert len(pool)==reader.row==2*len(rows)
        limits = court.limits
    for r in pool:
        assert r["early"] is not None
    write(OUT,files,rows=pool,limits=limits,cpu=process_time())
    print(len(pool),process_time(),flush=True)


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
