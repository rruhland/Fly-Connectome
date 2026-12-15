"""CL035 exploratory within-arrival alignment of diagnostic errors with stable wins."""
import json
import numpy as np
from .posture_transfer import ROOT,DATA,memory,digest,read


def pairs(err,y):
    # Lower cost ranks better. Compare each successful movement with every unsuccessful one.
    gap = err[~y,None]-err[None,y]
    return float(np.mean((gap>0)+.5*(gap==0))) if gap.size else None


def evaluate(d,choices):
    y = d['stress'].all(1)
    err = np.linalg.norm(d['error'],axis=1)
    target = d['target']
    joint = np.max(abs((target[:,7:12]-d['initial'])/target[:,:1]),axis=1)
    metrics = dict(measured_tracking=err,required_rate=joint,geometry=memory.cost(target),
                   intended_radius=target[:,18],needed_speed=target[:,19])
    valid = np.logical_and.reduce([np.isfinite(v) for v in metrics.values()])
    rows = []
    for i in np.unique(d['index']):
        ix = (i==d['index'])&valid
        if not y[ix].any() or y[ix].all():
            continue
        rows.append(dict(index=int(i),**{k:pairs(v[ix],y[ix]) for k,v in metrics.items()}))
    scores = {k:float(np.mean([r[k] for r in rows])) for k in metrics}
    displaced = {}
    pick = choices['carry']
    for r in ('reset','frozen','geometry','simple','wins','faults'):
        other = choices[r]
        h,g = y[pick],y[other]
        displaced[r] = dict(changed=int(np.count_nonzero(np.array(pick)!=other)),
            gained=d['index'][pick][h&~g].tolist(),lost=d['index'][pick][~h&g].tolist())
    return dict(per_arrival=rows,means=scores,displaced=displaced,
                missing=int((~valid).sum()),actions=len(y))


def report():
    later = read(ROOT/'results.json')
    early = read(memory.ROOT/'results.json')
    with np.load(DATA) as b,np.load(memory.DATA) as a:
        return dict(early=evaluate(dict(a),early['selected']),
                    transfer=evaluate(dict(b),{k:v['second'] for k,v in later['choices'].items()}),
                    pins={str(p):digest(p) for p in (DATA,memory.DATA,ROOT/'results.json',memory.ROOT/'results.json')})


if __name__=='__main__':
    data = report()
    (ROOT/'limits.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for row in data.values():
        if 'means' in row:
            print(len(row['per_arrival']),row['means'],row['missing'],row['actions'])
            print({k:(v['changed'],len(v['gained']),len(v['lost'])) for k,v in row['displaced'].items()})
