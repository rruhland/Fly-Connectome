"""CL1913. Scoring across unseen changes without telling the estimator."""
from pathlib import Path
import numpy as np
from . import rebound_curve as model, motion_return as new, repeat_damping as exp
from .motion_return import films,pair,sessions

ROOT = Path("artifacts/cl1913_rebound_curve")
RESULT = ROOT/"results.json.gz"
SERIES = ("constant","speed","constant_first","speed_first",*new.ROLES)


def sample(detections):
    partial = None
    read = None
    for j,d in enumerate(detections):
        if d["gate"]["verified"]:
            candidates = model.contacts(detections[:j+1])
            if candidates:
                partial = model.lesson(candidates[:1])
                if partial is not None:
                    read = d["gate"]["read"]
                    break
    items = model.contacts(detections)
    return partial,read,items,model.lesson(items)


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),*(Path(m.__file__) for m in
             (model,model.arc_balance,model.arc_balance.arc,new,exp,exp.physics.material,exp.physics.law))]
    cache,rows = {},{}
    for name in SERIES:
        earlier = name not in new.ROLES
        out = rows[name] = []
        for i in range(24):
            if i%6==0:
                memory = model.Memory()
            k = exp.LAWS[int(name.startswith("speed"))^int(name.endswith("first") and i%6 in (2,3))]
            path = exp.path(i,k) if earlier else new.path(i,name)
            if path not in cache:
                files.append(path)
                r, = pair.read(path)
                cache[path] = (r,sample(r["detections"]))
            film,(high,t,contacts,completed) = cache[path]
            prior,now = memory.predict(),memory.predict(high)
            memory.update(completed)
            truth = exp.physics.material.apparent(pair.fit.law.calibration(k,.62,2.,0.),model.QUERY,0.) if earlier else film["level"]
            hit = film["contacts"]
            lead = 1000*(hit[1]["time"]-t) if t is not None and len(hit)>1 else None
            out.append(dict(i=i,seed=film["seed"],target=truth,prior=prior,now=now,first=high,
                            read=t,lead=lead,contacts=contacts,lesson=completed,
                            learned=model.slope(memory.rows)))
    sessions.base.write(RESULT,dict(rows=rows,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
