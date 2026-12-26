"""CL1241. Reconstruct the physical prior and all online updates independently."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import personal_start as run,cross_axis
from .personal_start import arm,ROOT,ROLES
from .compact_transfer_score import original,linear,paired,sim,earlier,blend


def independently():
    broad = json.loads(arm.PRIOR.read_text())['broad']
    precision = np.linalg.inv(broad['P'])
    b = precision@broad['mean']
    for key,tape in arm.logs.read(StringIO(arm.logs.recorded())):
        q = np.array([x for _,_,x in tape])
        u = np.array([x for _,x,_ in tape])
        du = np.diff(u[:-1],axis=0,prepend=np.zeros((1,3)))
        design = np.lib.stride_tricks.sliding_window_view(np.pad(du,((7,0),(0,0))),8,axis=0)[:,:,::-1]
        for j in range(3):
            indices = slice(j*8,j*8+8)
            x = design[:,j]
            precision[indices,indices] += x.T@x
            b[indices] += x.T@np.diff(q[:,j])
    return dict(mean=np.linalg.solve(precision,b),P=np.linalg.inv(precision))


def verify(g):
    start = process_time()
    posterior = independently()
    old = original.panel.continuous.dense
    def dense(history,arms):
        init = dict(posterior)
        if history[0]['role']!='posterior':
            init['P'] = arms['broad']['P']
        return old(history,dict(arms,broad=init))
    with (patch.multiple(original,run=run,ROLES=ROLES),
          patch.object(original.panel.continuous,'dense',dense),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = [r for r in sim.play.read(run.prior.path(g)) if r['role']=='reference']
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        blend.check([dict(r,role='fresh') for r in rows])
        changed = False
        for j,(a,b) in enumerate(zip(rows,ref,strict=True)):
            assert a['seed']==123801+g*9+j and a['level']==run.level(g,j)
            assert all(a[f]==b[f] for f in ('seed','level','warm','framing','angle','release_z'))
            if changed:
                continue
            assert a['prefix']==b['prefix']
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert t['readout']['weights']!=u['readout']['weights']
                    changed = True
                    break
        assert changed
    return (*result[:-1],process_time()-start)


def main():
    init = independently()
    fit = run.learned()
    for k,v in init.items():
        np.testing.assert_allclose(fit[k],v,atol=1.e-10,rtol=0.)
    proof = ROOT/'source.json'
    proof.write_text(json.dumps(dict(source=arm.logs.SOURCE,digest=sha256(arm.logs.recorded().encode()).hexdigest(),
                                     updates=fit['updates'],mean=fit['mean'],P=fit['P']))+'\n')
    files = {Path(__file__),Path(run.__file__),Path(arm.__file__),Path(arm.logs.__file__),Path(cross_axis.__file__),
             ROOT/'PROTOCOL.md',proof,arm.PRIOR,*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(reference=run.prior),'blend')


if __name__=='__main__':
    main()
