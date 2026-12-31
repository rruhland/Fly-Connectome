"""CL2133. Identify speed saturation during direction changes from public encoder pairs."""
from pathlib import Path
from time import process_time
import numpy as np

from .long_rally133_cases import TRAIN,ROOT,read,write

FIT = ROOT/"response.json"


def factors(q,v):
    """One local linear dynamic on each side of a smoothed velocity saturation."""
    return np.column_stack((np.ones(len(q)),q[:,1:4],v))


def data(rows):
    pairs = []
    for s in rows:
        n = s["n"]
        q = np.array(s["q"][:n])
        r = np.array(s["ref"][:n])
        # Reflection keeps pan and wrist roll symmetric in velocity.
        for axis in (1.,-1.):
            sign = np.array([axis,1.,1.,1.,axis])
            v = np.diff(q,axis=0)*sign
            pairs.append(np.stack((q[1:-1]*sign,v[:-1],v[1:],(r[2:]-q[1:-1])*sign,
                                   (r[1:-1]-q[1:-1])*sign),axis=1))
    return np.concatenate(pairs).transpose(1,0,2)


def prediction(b,z,current,lag):
    center = z @ b[:9] + b[9]*current + b[10]*lag
    mean = z @ b[11:20]
    width = b[20]
    x = center-mean
    # Smooth approximation of a clipped rate.
    return mean + .5*(np.sqrt((x+width)**2+b[21]**2) - np.sqrt((x-width)**2+b[21]**2))


def fit(rows):
    from scipy.optimize import least_squares
    q,v,y,e,lag = data(rows)
    z = factors(q,v)
    ans = []
    for j in range(5):
        b = np.zeros(22)
        b[4+j],b[9],b[15+j],b[20],b[21] = .12,.85,.61,.014,.003
        def residual(w):
            r = (prediction(w,z,e[:,j],lag[:,j])-y[:,j])
            return np.r_[r,.01*w]
        result = least_squares(residual,b,loss="soft_l1",f_scale=.0015,ftol=1.e-5,
                               max_nfev=32)
        ans.append(result.x)
    return np.array(ans)


def evaluate(rows,weights):
    refs = np.zeros((46,len(rows),5))
    actual = np.zeros_like(refs)
    for i,s in enumerate(rows):
        q = np.array(s["q"])
        r = np.array(s["ref"])
        refs[:len(r),i],actual[:len(q),i] = r,q
    estimated = actual.copy()
    count = np.array([s["n"] for s in rows])
    for i in range(5,46):
        q = estimated[i-1]
        z = factors(q,q-estimated[i-2])
        lag = refs[i-1]-q
        demand = refs[i]-q
        rate = np.stack([prediction(w,z,demand[:,j],lag[:,j]) for j,w in enumerate(weights)],axis=1)
        estimated[i] = q + rate
    out = {}
    for j in (5,9,14,-1):
        k = count-1 if j==-1 else np.full(len(rows),j)
        i = np.arange(len(rows))[k<count]
        k = k[i]
        def summary(x):
            delta = x[k,i]-actual[k,i]
            speed = delta-x[k-1,i]+actual[k-1,i]
            return dict(position=np.mean(abs(delta),axis=0),velocity=np.mean(abs(speed),axis=0),
                        tail=np.quantile(abs(delta),.95,axis=0))
        out[str(j)] = dict(n=len(i),model=summary(estimated),direct=summary(refs))
    return out


def run():
    files = {Path(__file__)}
    rows = read(TRAIN,files)["rows"]
    train = [s for s in rows if s["index"][0]!="2071"]
    test = [s for s in rows if s["index"][0]=="2071"]
    # CL2071 reuses some earlier launch conditions. This diagnoses response fit only.
    weights = fit(train)
    diagnostics = evaluate(test,weights)
    print(weights)
    print(diagnostics)
    print(process_time(),flush=True)
    write(FIT,files,weights=weights,check=diagnostics,n=len(train),cpu=process_time())


if __name__=="__main__":
    run()
