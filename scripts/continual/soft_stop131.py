"""Public command, feedback and exposure history. No simulated state."""
from math import isfinite

N=24


def raw(w,requested,rate,reference,q,dq,age):
    if len(w)!=N or not isfinite(age) or age<0:
        raise ValueError("invalid exposure history")
    if any(len(v)!=3 for v in (requested,rate,reference,q,dq)):
        raise ValueError("expected three rates")
    age=min(1.6,max(0.,(age-.038)/.097))
    error=[target-now for target,now in zip(reference,q,strict=True)]
    xs=(requested,rate,error,dq)
    common=[sum(v)/3. for v in xs]
    out=[]
    for i in range(3):
        x=[v[i] for v in xs]+common
        base=voluntary=0.
        for j,y in enumerate(x):
            base+=w[j]*y
            voluntary+=w[j+8]*y
        for j in range(4):
            voluntary+=w[16+4*int(i>0)+j]*x[j]
        out.append(requested[i]+.028*base+.18*age*voluntary)
    if not all(map(isfinite,out)):
        raise ValueError("invalid movement")
    return out
