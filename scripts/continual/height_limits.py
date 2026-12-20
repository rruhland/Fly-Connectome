"""CL663 post-hoc. Where does vertical displacement disappear?"""
from pathlib import Path
from time import process_time
import numpy as np
from .height_transport import ROOT,DZ,body,bridge
from .bridge_score import worker,digest,pins,engine


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'results.json',engine.motor.BANK,Path(bridge.__file__),body.MODEL,Path(body.__file__)}
    stride,lo,hi = engine.motor.Motor(False).limits[:,:5]
    print(stride,lo,hi)

    results = []
    for slot in range(4):
        src = ROOT/f'case-{slot}.json.gz'
        files.add(src)
        for r in worker._read(src)['rows']:
            k = round(r['key'][2]*60)
            if min(r['steps'][1:])<=k:
                continue
            q = np.array(r['q'])[1:,:k+1]
            u = np.array(r['u'])[1:,:k]
            # Relative command clipping and proximity to physical joint stops.
            limit = np.minimum(abs(q-hi),abs(q-lo))
            results.append(dict(late=(limit[:,-4:]<.01).any(axis=1).tolist(),stop=(limit<.01).any(axis=1).tolist(),
                                capped=(abs(u)>=.8-1.e-12).sum(1).tolist(),
                                near=(limit.min(1)*1000).tolist()))
    out = dict(n=len(results))
    for key in results[0]:
        a = np.array([r[key] for r in results])
        out[key] = (a.sum(0) if key in ('stop','late') else np.median(a,axis=0)).tolist()
    print(out)
    worker._write(ROOT/'limits.json',dict(**out,cpu=process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()
