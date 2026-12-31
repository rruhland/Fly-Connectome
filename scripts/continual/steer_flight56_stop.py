"""CL2056. Post hoc held-travel sensitivity on shared activations."""
from time import process_time
import json
import numpy as np

from . import steer_flight56_transfer as play
from .steer_flight56_transfer import ROOT,delivery,T


def observations(a,b):
    assert (a["i"],a["j"],a["start"])==(b["i"],b["j"],b["start"])
    def features(r):
        return [r["end"]-r["start"],*r["measured"],r["coast"],*r["held_axes"][1:4]]
    return [features(a),features(b)]


def analyze(body):
    data = delivery.read(play.path(body))
    histories = data["histories"]
    samples = {k:[] for k in ("active","matched","opening")}
    for left,right in zip(histories["learned"],histories["ordinary"],strict=True):
        for j in range(1,T):
            a,b = [data["rows"][h[j]["row"]] for h in (left,right)]
            if not a["active"] or not b["active"]:
                continue
            x = observations(a,b)
            samples["active"].append(x)
            if "early" in a and "early" in b and b["early"][0]>0. and abs(a["early"][0]/b["early"][0]-1.)<=.1:
                samples["matched"].append(x)
            if min(a["combined"],b["combined"]):
                samples["opening"].append(x)
    return {k:dict(n=len(v),means=np.mean(v,axis=0).tolist() if v else None,
                   lower=sum(x[5]<y[5] for x,y in v)) for k,v in samples.items()}


def run():
    start = process_time()
    data = {k:analyze(k) for k in play.BODIES}
    fields = ["reads","speed","jerk","jerk_per_speed","turns","held","shoulder","elbow","wrist"]
    with (ROOT/"stop.json").open("x") as f:
        json.dump(dict(study="CL2056",data=data,fields=fields,order=["learned","ordinary"],
                       cpu=process_time()-start),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    run()
