"""CL1903. Forced exchanges and hindsight scores on paired earlier camera histories."""
from pathlib import Path
import gzip
from hashlib import sha256
import json
from time import process_time

import numpy as np

from . import repeat_damping_report as audit

ROOT = Path("artifacts/cl1903_material_partition")
RESULT = ROOT/"results.json.gz"
LAWS = ("constant","speed")
FACTORS = ("both","setup","material","neither")
CHOICES = ("base","full")


def latest(rows,group,slot):
    start = group*6
    for row in reversed(rows[start:start+slot]):
        if row["lesson"] is not None and row["cue"] is not None:
            assert row["i"]//6==group and row["i"]%6<slot
            return row
    return None


def exchange(data):
    for l,k in enumerate(LAWS):
        for d in data[k]:
            h = audit.target(d)
            group,slot = divmod(d["i"],6)
            if h is None or not slot:
                continue
            before = d["cue"]["nominal"]
            result = dict(seed=d["seed"],law=k,group=group,slot=slot,target=h,nominal=before)
            for j,name in enumerate(FACTORS):
                source = data[LAWS[l^(j%2)]]
                r = latest(source,(group+j//2)%4,slot)
                item = None
                if r is not None:
                    y = r["lesson"]
                    diff = np.clip(y-r["cue"]["nominal"],-40,40)
                    item = dict(seed=r["seed"],law=r["panel"],correction=before+diff,height=y)
                result[name] = item
            if result["both"] is not None:
                assert d["forecast"]["values"]["latest"]==result["both"]["correction"]
            yield result


def summarize(records,field):
    common = [r for r in records if all(r[k] is not None for k in FACTORS)]
    y = np.array([r["target"] for r in common])
    g = np.array([r["group"] for r in common])
    errors = {k:np.abs(np.array([r[k][field] for r in common])-y) for k in FACTORS}
    def mean(x):
        return [x.mean(),*[x[g!=i].mean() for i in range(4)]]
    a,b,c,d = errors.values()
    return dict(n=len(y),nominal=mean(abs(y-np.array([r["nominal"] for r in common]))),
                mae={k:mean(x) for k,x in errors.items()},
                gain_setup=mean((c+d-a-b)/2),gain_material=mean((b+d-a-c)/2),
                interaction=mean((b-a)-(d-c)))


def advantage(values):
    v = np.array(values)
    if v.shape!=(2,2):
        raise ValueError("Expected two paired contexts at both choices")
    return dict(shared=v.sum(0).max(),separate=v.max(1).sum(),gap=v.max(1).sum()-v.sum(0).max())


def opportunity(rows):
    for a,b in zip(*(rows[k] for k in LAWS),strict=True):
        assert a["seed"]==b["seed"]
        q = dict(seed=a["seed"],group=a["history"],cue_equal=a["cue"]==b["cue"],
                 same_pitch={k:a[k]["pitch"]==b[k]["pitch"] for k in CHOICES},
                 cue_present=[v["cue"] is not None for v in (a,b)])
        for metric in ("n","high","floor","strong"):
            values = [[r[k][metric] for k in CHOICES] for r in (a,b)]
            q[metric] = dict(values=values,**advantage(values))
        yield q


def main():
    now = process_time()
    rows = json.loads(gzip.decompress(audit.RESULT.read_bytes()))["rows"]
    cases = list(exchange(rows))
    options = list(opportunity(rows))
    stats = {k:summarize(cases,k) for k in ("correction","height")}
    totals = {k:dict(shared=sum(r[k]["shared"] for r in options),
                     separate=sum(r[k]["separate"] for r in options),
                     affected=[r["seed"] for r in options if r[k]["gap"]])
              for k in ("n","high","floor","strong")}
    files = [Path(__file__),ROOT/"PROTOCOL.md",audit.RESULT,Path(audit.__file__)]
    pins = {str(f):sha256(f.read_bytes()).hexdigest() for f in files}
    output = dict(stats=stats,cases=cases,options=options,totals=totals,pins=pins,cpu=process_time()-now)
    with RESULT.open("xb") as f:
        f.write(gzip.compress(json.dumps(output,default=lambda t:t.tolist(),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main()
