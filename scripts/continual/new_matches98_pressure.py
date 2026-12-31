"""CL2098. Probe the TT2260 request function on hypothetical return contexts."""
from collections import Counter
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import new_matches98 as source
from .new_matches98_native import ROOT, PROBES, pins
from .new_matches98_score import dump, quantiles


def exercise(q):
    A = dict(xyz=[-.24,-1.10,.95],velocity=[-.6,-2.65,.1])
    B = dict(xyz=[.24,-1.10,1.25],velocity=[.6,-4.40,.1])
    ball = [0.,-1.2,1.]
    incoming = [0.,4.,.9]
    s = PROBES[0]
    targets = []
    kinds = Counter()
    for i in range(s.starts):
        c,_ = s.serve(i,0)
        for leg in range(1,25):
            kinds[q.request(c,leg,A)] += 1
            targets.append([q.draw(c,leg,context,ball,incoming) for context in (A,B)])
    a,b = np.array(targets).transpose(1,0,2)
    return dict(n=len(targets), families=dict(kinds), left_low_slow=quantiles(a),
                right_high_fast=quantiles(b), changed_side=int((a[:,0]*b[:,0]<0).sum()),
                faster_by_one=int(((a[:,3]-b[:,3])>1.).sum()),
                higher_by_15cm=int(((a[:,2]-b[:,2])>.15).sum()),
                deeper_by_25cm=int(((a[:,1]-b[:,1])<-.25).sum()),
                changed=int(np.any(a!=b, axis=1).sum()), digest=source.digest(targets))


def run():
    sys.setrecursionlimit(7800)
    t = process_time()
    from scripts.experimental import tt2260_low_after_high as far
    results = exercise(far.Q)
    files = [Path(__file__),ROOT/"PRESSURE.md",ROOT/"PROTOCOL.md",Path(source.__file__),
             Path(__file__).with_name("new_matches98_native.py"),
             Path(__file__).with_name("new_matches98_score.py"),Path(far.__file__),
             Path(far.Q.__file__),Path(far.Q.BASE.__code__.co_filename)]
    dump(ROOT/"pressure.json",dict(**results,pins=pins(files),cpu=process_time()-t))
    print(results)


if __name__ == "__main__":
    run()
