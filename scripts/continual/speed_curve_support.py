"""CL1981 post-lock diagnostic only. Check measured ball motion near a turn."""
import json
from pathlib import Path
from time import process_time
from hashlib import sha256

import numpy as np
from . import speed_curve as visual, speed_curve_calibration as c


def supported(time,ball,when):
    """Ascending image coordinate in metres and public timestamps in seconds."""
    t = np.asarray(time,dtype=float)-when
    y = np.asarray(ball,dtype=float)
    if t.ndim!=1 or y.shape!=t.shape or not (np.isfinite(y).all() and np.isfinite(t).all()):
        return False
    near = np.flatnonzero(abs(t)<=.044)
    if not len(near):
        return False
    i = near[np.argmin(y[near])]
    before = (t>=-.14)&(t<=min(-.02,t[i]-.02))
    after = (t<=.14)&(t>=max(.02,t[i]+.02))
    return bool(np.any(before&(y-y[i]>=.006)) and np.any(after&(y-y[i]>=.005)))


def count_noise(seed=198134,n=256):
    rng = np.random.default_rng(seed)
    t = np.broadcast_to(np.arange(visual.READS)/30.,(n,visual.READS))
    output = []
    for velocity in (0.,-.12,.12):
        for sigma in (0.,.0005,.0014):
            relative = t-rng.uniform(.23,.55,(n,1))
            y = .13+velocity*relative
            z = y-.022+relative*rng.uniform(.06,.23,(n,1))
            marks = y+rng.normal(0.,sigma,y.shape)
            data = visual.turns(t,marks,z)[:,:2]
            seen = np.any(data[:,:,2]>0,axis=1)
            kept = [any(a[2]>0 and supported(t[i],marks[i],a[3]) for a in x)
                    for i,x in enumerate(data)]
            output.append(dict(speed=velocity,sigma=sigma,n=n,raw=int(seen.sum()),guard=sum(kept)))
    return output


def replay():
    path = c.ROOT/"calibration-198100.npz"
    baseline = dict(np.load(path))
    rng = np.random.default_rng(int(baseline["seed"]))
    ws = [np.load(c.score.MOTORS[k])["weights"] for k in ("broad","desk","quick")]
    n = len(baseline["turns"])
    tallies = np.zeros((2,2,2),int)
    for i in range(n):
        p = c.draw(rng,i%len(c.GROUPS),1)[0]
        w = ws[0 if i<n//2 else int(rng.integers(3))]
        key = 100*int(baseline["seed"])+10000+i
        row,history,_ = c.previous.trial(w,p,key,key,changed=i//8%3==2,details=True,normalized=True)
        trace = visual.Trace()
        for args in history:
            trace.observe(*args)
        reading = trace.reading()
        assert row["power"]==baseline["power"][i]
        expected = baseline["turns"][i]
        if reading is None:
            assert not expected[:,:6].any()
            continue
        np.testing.assert_array_equal(expected[:,:6],reading.arcs)
        points = np.array(trace.points[:visual.READS])
        for j,a in enumerate(expected[:2]):
            if a[2]:
                accept = supported(points[:,0],points[:,1],a[3])
                tallies[j,int(a[6]>0),int(accept)] += 1
    return tallies.tolist()


def main():
    t0 = process_time()
    noise = count_noise()
    positive = replay()
    paths = [Path(__file__),Path(visual.__file__),Path(c.__file__),
             c.ROOT/"calibration-198100.npz",c.ROOT/"EVIDENCE.md"]
    hashes = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    with (c.ROOT/"support.json").open("x") as stream:
        json.dump(dict(noise=noise,positive=positive,pins=hashes,cpu=process_time()-t0),
                  stream,allow_nan=False,indent=1)
    print(noise,positive)


if __name__=="__main__":
    main()
