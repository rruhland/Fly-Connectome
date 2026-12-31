"""CL1992. Compare independent fits against the same initial correction."""
from time import process_time
import numpy as np
from . import edge_return_fit as train

ROOT = train.ROOT


def parameters(mode):
    if mode=="start":
        return train.law.initialize(),"tilt"
    if mode in ("curve","guard","broad"):
        return np.zeros(train.law.DIM),"none"
    fit = "tilt" if mode in ("static","biased","wrong_static","freeze_static") else "all"
    with np.load(train.archive(fit)) as data:
        w = data["gains"]
    cues = dict(static="tilt",biased="tilt",freeze_static="tilt",wrong_static="tilt",
                sense="all",freeze="all",freeze_rate="all",freeze_gain="all",uncertain="all")
    if mode=="wrong_static":
        w[:-4].reshape(3,-1)[:,[0,4]] *= -1.
    return w, cues.get(mode, mode)


def run():
    start = process_time()
    sample = train.work.pool("pilot",199206)
    labels = sample.label
    n = len(labels)
    scores = {}
    for mode in ("guard","start","static","sense","tilt","side","invert","tilt_flip","side_flip"):
        w,cue = parameters(mode)
        # Reissue in blocks to avoid constructing very large state histories.
        result = np.vstack([train.run(sample.take(slice(i,i+320)),w,cue) for i in range(0,n,320)])
        scores[mode] = result
        for label,select in (("all",labels<8),("fitted",labels<5),("weak",labels==0)):
            power = result[select,0]
            print(mode,label,len(power),int(power.sum()),[int((power>=k).sum()) for k in (1,2,3,4)],
                  int(result[select,1].sum()),round(process_time()-start,2),flush=True)
    return dict(**scores,label=labels,cpu=process_time()-start)


if __name__=="__main__":
    result = run()
    with (ROOT/"pilot206.npz").open("xb") as stream:
        np.savez_compressed(stream,**result)
