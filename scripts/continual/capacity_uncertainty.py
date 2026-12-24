"""CL773. Shared reference upper estimates across hidden response changes."""
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import repeat_capacity as cap

ROOT=Path("artifacts/cl773_capacity_uncertainty")
# Blade gain present, actuator order swapped, flex frequency raised.
A,B,C,D=(False,False,False),(False,True,True),(True,False,False),(True,True,True)
E,F=(True,False,True),(True,True,False)
GROUPS=dict(rigid=[A,B],flex=[C,D],blade_normal=[A,C],blade_swap=[B,D],
            frequency_normal=[C,E],frequency_swap=[F,D],all=[A,B,C,D])


def compute(n):
    p=(np.arange(-10,30)+.5)/20
    kernels={(b,s,f):cap.kernel(n,p,cap.plant(b,f),s) for b,s,f in (A,B,C,D,E,F)}
    out={}
    for k,variants in GROUPS.items():
        speeds=[]
        for j in range(20):
            tilt,lift=[np.vstack([kernels[v][i][j:j+21] for v in variants]) for i in range(2)]
            speeds.append(cap.best(tilt,lift,n,True))
        v=cap.incoming(n)
        out[k]=dict(speeds=speeds,least_e=(v-max(speeds))/(v+max(speeds)),
                    phases=[sum(x>=cap.need(n,e) for x in speeds) for e in cap.LEVELS])
    return out


if __name__=='__main__':
    start=process_time()
    rows={str(n):compute(n) for n in cap.PERIODS}
    (ROOT/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for n,d in rows.items():
        print(n,[round(max(x['speeds'])*1000) for x in d.values()],[x['phases'] for x in d.values()])
    print('CPU',process_time()-start)
