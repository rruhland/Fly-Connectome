"""CL1048. Reuse CL1039's independent replay and evaluation endpoints."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import mode_play_score as parent, positive_credit as run, pending_lift as pending
from .positive_credit import ROOT
from .mode_play_score import fit,score
from . import speed_margin as rule


def audit(rows,original,g):
    audit_data = {k:[] for k in run.ROLES}
    first = original[0]
    learned = fit.identify(fit.camera.observe(first['trace'],0,2.,0.),first['delay_ms'])
    params = dict(local=learned,swapped=run.swapped(g))
    for r in rows:
        if not r['offer']:
            assert r['tool_mode'] is None
            assert all(r[k]==first[k] for k in ('prefix','calibration','warm','idle','trace','lesson','contacts'))
            continue
        p = params[r['role']]
        assert r['tool_mode']==p
        trace = r['trace']
        tap = rule.tap(p)
        origin = np.array(r['prefix']['origin'][1:4])
        for i,v in enumerate(trace):
            a = v['readout']
            if not a:
                continue
            pending.rates.inspect(dict(a,change=a['nominal']))
            values = pending.predict(trace[:i+1],{'local':p})
            gap = max(0.,values['bank']-values['local']) if a['demand']>0 else 0.
            np.testing.assert_allclose(gap,1000*a['deficit'],atol=1.e-6,rtol=0)
            rows = [30*b*np.convolve(w,tap) for b,w in zip(pending.rates.LEVER,a['weights'],strict=True)]
            energy = 16**2+sum(v@v for v in rows)
            gain = rule.check.impulse(a['weights'],tap,a['h'])
            np.testing.assert_allclose(a['change'],a['nominal']+gain*gap/energy,atol=1.e-8,rtol=0)
            old = np.array(trace[i-1]['issued'][1:4])
            baseline = rule.check.issue(old,origin,np.array(a['nominal']))
            received = rule.check.issue(old,origin,np.array(a['change']))
            assert np.array_equal(old+received,v['issued'][1:4])
            delta = received-baseline
            assert float(delta@gain)>=-1.e-8
            audit_data[r['role']].append(dict(seed=r['seed'],i=v['i'],gap=gap,
                changed=bool(delta.any()),gain=float(delta@gain)))
    params['writes'] = audit_data
    return params


def main():
    original = score.save
    def save(root,files,*args):
        files.update(Path(m.__file__) for m in (pending,pending.rates,pending.rates.transfer,pending.run,rule,rule.check))
        files.add(Path(__file__))
        original(root,files,*args)
    with patch.multiple(parent,ROOT=ROOT,run=run,audit=audit),patch.object(score,'save',save):
        parent.main()


if __name__=='__main__':
    main()
