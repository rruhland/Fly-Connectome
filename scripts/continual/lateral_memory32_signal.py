"""CL2032. Post-hoc camera residual checks against offline reissued contacts."""
from time import process_time
import numpy as np
from .lateral_memory32_panel import archive,assemble,ROOT,SECTIONS
from .lateral_memory32_trial import c


def audit(data,method):
    cases = [r for g in data["games"][method] for r in g]
    p = np.array(data["roster"]["params"]).reshape(-1,192)
    rows = []
    for lo in range(0,len(p),32):
        sl = slice(lo,lo+32)
        worlds = c.Court(p[sl])
        samples = worlds.advance([r["command"] for r in cases[sl]],dense=True)
        for j,(record,lane) in enumerate(zip(cases[sl],samples,strict=True)):
            signal = record["signal"]
            if signal is None:
                continue
            path = lane[:record["end"]].reshape(-1,26)
            hits = np.flatnonzero(path[:,c.CLOSING]>0)
            if len(hits)<2:
                continue
            k = hits[1]
            before,after = path[[k-1,k],c.VELOCITY][:,1]
            rows.append([lo+j,signal["when"]-path[k,c.TIME],before,after,signal["before"][0],
                         signal["after"][0],signal["after"][2]+signal["before"][2]])
    return np.array(rows)


def describe(x):
    def check(a,b):
        return dict(r=float(np.corrcoef(a,b)[0,1]),median_absolute_error=np.median(abs(a-b)),
                    matched_sign=np.sum(a*b>0))
    _,dt,incoming,post,first,last,n = x.T
    return dict(n=len(x),delay_ms=np.quantile(1000.*dt,[.1,.5,.9]),marks=np.quantile(n,[.1,.5,.9]),
                prior=check(incoming,first),after=check(post,last),
                change=check(post-incoming,last-first),error=check(post-.30*incoming,last-.30*first))


def main():
    start = process_time()
    rows = {}
    for level in SECTIONS:
        data = assemble(level)
        for key in ("prior","drift"):
            rows[level+"-"+key] = audit(data,key)
    summary = {k:describe(x) for k,x in rows.items()}
    for key in ("prior","drift"):
        summary[key] = describe(np.vstack([rows[level+"-"+key] for level in SECTIONS]))
    archive.save(ROOT/"signal.json.gz",dict(rows=rows,summary=summary,cpu=process_time()-start))


if __name__=="__main__":
    main()
