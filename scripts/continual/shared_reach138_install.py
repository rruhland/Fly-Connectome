"""Package only the direct readout and motion parameters for the paired benchmark."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_live as app
from .shared_reach138_cases import ROOT,read,write

OUT = ROOT/"installation.json"


def run():
    files = {Path(__file__)}
    read(ROOT/"first.json",files)
    early,prep,banks = app.base.load(files)
    arrays = dict(vars(early),**vars(prep))
    for i,b in enumerate(banks):
        arrays.update({"x"+str(i):b.keys,"z"+str(i):b.values,"c"+str(i):b.cost})
    assert all(np.isfinite(value).all() for value in arrays.values())
    with app.WEIGHTS.open("xb") as f:
        np.savez_compressed(f,**arrays)
    installed = app.load(files)
    for a,b in zip((early,prep,*banks),(installed.early,installed.prepare,*installed.banks),strict=True):
        assert set(vars(a))==set(vars(b))
        for k,x in vars(a).items():
            np.testing.assert_array_equal(x,vars(b)[k])
    write(OUT,files,shapes={k:list(v.shape) for k,v in arrays.items()},cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()
