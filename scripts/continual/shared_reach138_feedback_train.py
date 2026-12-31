"""Acquire a shared motion and a response coefficient for each practice neighborhood."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_bundle as teacher,shared_reach138_train as pilot
from .shared_reach138_cases import ROOT,read,write


def acquire(source="first",target="coupled"):
    files = {Path(__file__),Path(teacher.__file__),Path(pilot.__file__)}
    read(ROOT/f"{source}.json",files)
    prep,limits = pilot.prior(files)
    solve = teacher.practice(files,limits)
    save,info = dict(vars(prep)),{}
    with np.load(ROOT/f"{source}.npz") as previous:
        for s in ("0","1"):
            x = previous["x"+s]
            z = previous["z"+s]
            key = np.column_stack((x,np.zeros((len(x),5)),x[:,6:],np.zeros((len(x),5))))
            blocks = []
            for i in range(0,len(key),32):
                block = solve(key[i:i+32],z[i:i+32],bool(int(s)))
                assert np.isfinite(block).all() and (block[:,-1]<=block[:,-2]+1.e-9).all()
                blocks.append(block)
                if i%1280==0:
                    print(s,i,len(key),process_time(),flush=True)
            response = np.vstack(blocks)
            info[s] = dict(n=len(x),quantiles=np.quantile(response[:,-2:],[.1,.5,.9,.99],axis=0))
            print(s,info[s],process_time(),flush=True)
            save.update({"x"+s:x,"z"+s:response[:,:22],"c"+s:response[:,-1]*.22})
    path = ROOT/f"{target}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,**save)
    write(ROOT/f"{target}.json",files|{path},info=info,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    acquire(*sys.argv[1:])
