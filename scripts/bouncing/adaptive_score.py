"""Vision 06. Public prequential camera clock selection with hidden switches."""
from pathlib import Path
import json

import numpy as np

from .adaptive_clock import Adaptive
from .jitter_score import sequence

ROOT = Path("artifacts/real_bouncing/vision06")


def trial(seed, period, variable, switch):
    model = Adaptive()
    for i,(_,t,ball,z) in enumerate(sequence(seed,period,variable,200,switch)):
        k,values,errors = model.observe(t,ball)
        pixels = errors+[errors[k]] if len(errors)==2 else None
        heights = None
        if None not in values:
            h = [1000*abs(x[0]-z) for x in values]
            heights = h+[h[k]]
        yield i,k,pixels,heights


def report():
    results = {}
    for switch in (False,True):
        for variable in (False,True):
            mode = ("variable" if variable else "regular")+("_switch" if switch else "")
            rows = [r for index,period in enumerate((.22,.27,.31,.38))
                    for seed in range(40) for r in trial(20500+100*index+seed,period,variable,switch)]
            def stats(a,b):
                selected = [r for r in rows if a<=r[0]<b]
                def metric(j):
                    data = np.asarray([r[j] for r in selected if r[j] is not None])
                    return dict(n=len(data),mae=data.mean(axis=0).tolist())
                return dict(fitted=float(np.mean([r[1] for r in selected])),
                            next_px=metric(2),height_mm=metric(3))
            results[mode] = dict(all=stats(0,200),first=stats(0,20),before=stats(80,100),
                                 after=stats(100,120),last=stats(180,200))
            print(mode,results[mode]["all"],flush=True)
    return results


if __name__=="__main__":
    result = report()
    (ROOT/"results.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
