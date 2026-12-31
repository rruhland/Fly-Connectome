"""CL2113. Recover a feasible transit and terminal-speed budget from paired encoders."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import high_drive113_trials as pilot
from .high_drive113_trials import ROOT, TRAIN, checked, save, teach, match

OUT = ROOT/"measured.json.gz"


def measure(rows, origin):
    b = np.array([u["code"] for r in rows for u in r["results"]])
    y = np.array([u["measured"] for r in rows for u in r["results"]])
    x = np.repeat([r["ref"] for r in origin],5,axis=0)
    last = np.repeat([r["tape"][0] for r in origin],5,axis=0)*(5.2/60.)
    def implied(u):
        return (u[:,:5]-x-teach.TURN*u[:,5:10]-2.*last)/(b[:,10,None]-teach.TURN-2.)
    def stats(u):
        return dict(drive=np.median(abs(u[:,5:10]),axis=0).tolist(),
                    transit=np.median(abs(implied(u)),axis=0).tolist())
    speed = np.round(np.percentile(abs(y[:,5:10]),75,axis=0),3)
    budget = np.minimum(teach.CAP,speed+[.01,.011,.009,0.,0.])
    return dict(speed=speed.tolist(),budget=budget.tolist(),requested=stats(b),measured=stats(y))


def solve(rows,body,shift,rates):
    with patch.multiple(teach,CAP=np.array(rates["budget"]),SPEED=np.array(rates["speed"])):
        return np.concatenate([teach.solve(rows[k:k+16],body,shift,1) for k in range(0,len(rows),16)])


def run():
    files = {Path(__file__), Path(pilot.__file__), ROOT/"RESPONSE.md"}
    samples = checked(TRAIN,files)["rows"]
    fixed = checked(pilot.OUT,files)["rows"]
    rates = measure(fixed,samples)
    body,shift,_ = teach.sample.high.load(files)
    estimates = solve(samples,body,shift,rates)
    rows = []
    with match.native(files) as court:
        for row,options in zip(samples,estimates,strict=True):
            j = int(np.argmin(options[:,-1]))
            trials = pilot.batch(row,court,options[:,:11])
            if row["fault"]:
                print(row["index"],j,[int(r["grade"]["win"]) for r in trials],
                      np.round(trials[j]["grade"]["exit"][2:5],2),flush=True)
            rows.append(dict(index=row["index"],choice=j,options=options.tolist(),results=trials))
    save(OUT,files,rows=rows,rates=rates)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
