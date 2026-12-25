"""CL1041. Reuse CL1039's independent replay and evaluation endpoints."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import mode_play_score as parent, centered_lift as run, pending_lift as pending
from .centered_lift import ROOT
from .mode_play_score import fit,score


def audit(rows,original,g):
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
        for i,v in enumerate(trace):
            a = v['readout']
            if not a:
                continue
            pending.rates.inspect(a)
            original_speeds = np.array(a['pending'][1:])-a['shift']
            baseline = dict(a,pending=[a['pending'][0],*original_speeds])
            values = pending.predict(trace[:i]+[dict(v,readout=baseline)],{'local':p})
            np.testing.assert_allclose(values['local']-values['bank'],1000*a['shift'],atol=1.e-6,rtol=0)
    return params


def main():
    original = score.save
    def save(root,files,*args):
        files.update(Path(m.__file__) for m in (pending,pending.rates,pending.rates.transfer,pending.run))
        files.add(Path(__file__))
        original(root,files,*args)
    with patch.multiple(parent,ROOT=ROOT,run=run,audit=audit),patch.object(score,'save',save):
        parent.main()


if __name__=='__main__':
    main()
