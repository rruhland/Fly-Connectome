"""Acquire a motor from observed ascent time and arm velocity, after the original preparation."""
from pathlib import Path
from time import process_time
import numpy as np
from . import long_rally133_feedback as update, long_rally133_fit as fit
from .long_rally133_cases import ROOT,TRAIN,read,write,live


def run():
    files = {Path(__file__),Path(update.__file__),update.PLAN,Path(update.camera.__file__)}
    acquisition = read(ROOT/"pilot.json",files)
    calibration = {k:np.array(v) for k,v in acquisition["calibration"].items()}
    limits = np.load(ROOT/"pilot.npz")["limits"]
    weights = np.asarray(read(fit.response.FIT,files)["weights"])
    model = fit.engine(weights,limits)
    prior = live.load(files)
    data = [[],[]]
    counts = {}
    for s in read(TRAIN,files)["rows"]:
        look = update.Rising(prior,s["public"]["f"])
        for k,packet in enumerate(s["x"][:s["n"]]):
            q = np.array(s["q"][k])
            sample = look.step(packet,q)
            if sample is None:
                continue
            _,f = sample
            a,side,i = update.address(f,k,q,s["q"][k-1],s["ref"][k],
                                      np.array(s["prior"][k-1]),limits[0])
            data[i].append(a)
            counts[s["branch"]] = counts.get(s["branch"],0)+1
            break
    print(counts,flush=True)
    rng = np.random.default_rng(2133002)
    save,summary = {},{}
    for i,group in enumerate(data):
        rep = 28
        x = np.repeat(group,rep,axis=0)
        delta = rng.normal(size=x.shape)*[.026,.028,.015,.17,.2,.21,
                .042,.034,.036,.035,.038,.003,.003,.003,.003,.003,
                .011,.014,.013,.011,.012,.003,.003,.003,.003,.003]
        delta[:,16:21] += .93*delta[:,6:11]
        delta[:,21:] += .75*delta[:,11:16]
        delta[::rep] = 0.
        x += delta
        x[:,0] = np.maximum(x[:,0],-.016)
        x[:,2] = np.maximum(x[:,2],.129)
        v = acquisition["info"][str(i)]
        low,high = np.array(v["low"]),np.array(v["high"])
        center = low+(high-low)*np.clip((x[:,1:2]-1.028)/.21,0.,1.)
        print(i,len(x),process_time(),flush=True)
        output = np.vstack([fit.solve(x[j],prior.body,limits,model,calibration,center[j],bool(i),(16,12))
                            for j in np.array_split(np.arange(len(x)),(len(x)+95)//96)])
        s = str(i)
        save.update({"k"+s:x,"z"+s:output[:,12:23],"c"+s:output[:,23]})
        summary[s] = dict(n=len(x),cost=np.quantile(output[:,23],[.1,.5,.9,.95,.99]))
        print(summary[s],process_time(),flush=True)
    assert all(np.isfinite(v).all() for v in save.values())
    with update.BANK.open("xb") as stream:
        np.savez_compressed(stream,**save)
    write(update.FIT,files|{update.BANK},counts=counts,summary=summary,cpu=process_time())


if __name__=="__main__":
    run()
