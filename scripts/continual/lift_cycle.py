"""CL1273. Offline sustained motion diagnostic under two-mode tool response."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import repeat_capacity as cap, response_shape as shape, drop_start as setup

ROOT = Path('artifacts/cl1273_lift_cycle')
FIT = shape.ROOT/'results.json'


def response(ages,w,modes,y):
    """Response to each unit joint step. y is signed across the moving face in m."""
    rates = np.diff(w,axis=1,prepend=0.)*30
    changes = np.diff(rates,axis=1,prepend=0.,append=0.)
    lag = np.asarray(ages)[:,None]-.96-np.arange(changes.shape[1])
    dt = np.maximum(lag,0)/30
    bend = sum(gain*np.exp(-d*dt)*(np.cos(omega*dt)-d/omega*np.sin(omega*dt))
               for omega,d,gain in modes)
    angular = (lag>0)@changes.T
    base = ((lag>0)*(1-bend))@changes.T*(shape.LEVER*.001)
    return dt@changes.T,base-y*np.deg2rad(angular)


def kernel(period,phases,w,modes,y):
    count = int(np.ceil(30*30/min(m[1] for m in modes)))+16
    ages = (np.asarray(phases)[:,None]+np.arange(-1,count+1)).ravel()
    matrices = []
    for v in response(ages,w,modes,y):
        # Change step response to pulses and group by winding around the cycle.
        pulses = np.diff(v.reshape(len(phases),-1,3),axis=1)
        slots = np.stack([pulses[:,(-i)%period::period].sum(axis=1) for i in range(period)],axis=1)
        matrices.append(slots.reshape(len(phases),-1))
    return matrices


def scan(k,g,w,n,y):
    order = [1,0,2] if g%2 else [0,1,2]
    modes = setup.TOOLS['abcd'[g]]
    a,b = kernel(n,(np.arange(-10,30)+.5)/20,w[order],modes,y)
    for half in (0,10):
        speeds = []
        for j in range(10,30):
            s = slice(j-half,j+half+1)
            speeds.append(cap.best(a[s],b[s],n,True))
        v = cap.incoming(n)
        peak = max(speeds)
        yield dict(body=k,room=g,n=n,y=y,half=half,rise=cap.height(n),speeds=speeds,peak=peak,
                   least_e=(v-peak)/(v+peak),passes={str(e):sum(x>=cap.need(n,e) for x in speeds)
                                                     for e in setup.LEVEL})


def main():
    start = process_time()
    fits = json.loads(FIT.read_text())['fits']
    rows = [r for k in ('original','elbow') for g in range(4) for n in cap.PERIODS
            for y in (-.06,0.,.06) for r in scan(k,g,np.asarray(fits[k]),n,y)]
    files = {Path(__file__),Path(cap.__file__),Path(cap.room.__file__),Path(setup.__file__),
             Path(shape.__file__),Path(shape.__file__).with_name('opening_replay.py'),FIT,ROOT/'PROTOCOL.md'}
    out = dict(rows=rows,cpu=process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(len(rows),out['cpu'])


if __name__=='__main__':
    main()
