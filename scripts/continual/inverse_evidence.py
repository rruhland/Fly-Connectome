"""CL464. Compare two inverse memories before observing the new label."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from . import local_inverse as local,transfer_audit as audit
from .local_inverse import test

ROOT = Path('artifacts/cl464_inverse_evidence')
UNIT = test.interface.pulses.PERIOD


def residual(m,q):
    ref,tracking,v,action = m.recent[-2]
    x = np.stack([(q-ref)/(2*m.stride),(q-m.previous)/m.stride,tracking,v])
    return np.linalg.solve(m.gram[1],m.target[1])@x-action


def intended(record):
    b = test.interface.Limited(test.snapshot.restore(slow=True),False)
    rows = []
    for (x,q,*_),act in zip(record['history'],record['tape']['actions'],strict=True):
        cmd = b.step(None if x is None else np.asarray(x),np.asarray(q))
        np.testing.assert_array_equal(np.r_[cmd,0.],act)
        m = b.player.model
        rows.append((np.asarray(q),m.recent[-1][0].copy(),m.recent[-1][3].copy()))
    return rows


def evaluate(rows,shift):
    prior = test.snapshot.restore().model
    diagonal = deepcopy(prior)
    local.temporary(diagonal,'diagonal')
    models = [prior,diagonal]
    loss = np.zeros(2)
    checkpoints = []
    settling = []
    for i,(raw,ref,u) in enumerate(rows):
        if i%2==0:
            q = UNIT*np.rint(raw/UNIT+shift)
            if i in (6,8,10):
                settling.append(np.rint((q-rows[0][1])/UNIT))
            if i>=2:
                loss += np.square([residual(m,q) for m in models]).sum(axis=1)
                if i in (16,30):
                    checkpoints.append(loss.tolist())
        for m in models:
            m.observe(q,ref,True)
            m.record(u)
    persistent = np.all(np.array(settling)>0,axis=0)|np.all(np.array(settling)<0,axis=0)
    return dict(shift=shift,t16=checkpoints[0],t30=checkpoints[1],total=loss.tolist(),
                persistent=np.flatnonzero(persistent).tolist())


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',Path(local.__file__),Path(test.__file__),
             Path(test.snapshot.achieved_motion.__file__),Path(audit.__file__)]
    results = []
    for i in range(2):
        path = test.ROOT/f'online-{i}.json.gz'
        files.append(path)
        rows = intended(audit.load(path)[0]['record'])
        for shift in (0.,-.25,.25):
            r = evaluate(rows,shift)
            a,b = r['t16']
            results.append(dict(slot=i,**r,match=a>b if i else a<b))
            print(i,shift,np.round(np.array([r[k] for k in ('t16','t30','total')])*1.e6,2).tolist(),r['persistent'])
    pins = {str(p.resolve().relative_to(Path.cwd())):test.snapshot.digest(p) for p in files}
    out = dict(results=results,pins=pins,passed=all(r['match'] for r in results))
    (ROOT/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
