"""CL1609. Recover CL1102's native state at each first public inward packet."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import offer_capture as capture,swing_states as swing,early_motion as vision

ROOT = Path('artifacts/cl1609_split_pace')


def points(slot,files):
    assert slot==0
    files.update(Path(m.__file__) for m in (vision,swing))
    files.add(Path(__file__))
    games = swing.run.train.load(swing.TAPE,files)['games']
    assert len(games)==24
    for i,g in enumerate(games):
        p, = g['points']
        assert g['complete'] and p['reason']=='arm_fault'
        obs = p['obs']
        save = {}
        for j,(previous,r) in enumerate(zip(g['requests'],g['requests'][1:]),1):
            t = r['tick']
            credit = next(k for k in range(previous['tick']+1,t+1) if obs[k][0])
            at,key = vision.read(((obs[k][1],k==t) for k in range(credit,t+1)),0)
            tick = credit+at
            assert key is not None and tick<t and tick not in save
            assert not np.any(np.asarray(p['actions'][tick:t])[:,:5])
            save[tick] = j,r
        assert len(save)==g['returns']
        yield i,p,save


def cases(files):
    with patch.multiple(capture,ROOT=ROOT,points=points):
        yield from capture.cases(0,files)


if __name__=='__main__':
    assert not (ROOT/'cuts-0.npz').exists() and not (ROOT/'cuts-0.json').exists()
    leads = [r['tick']-tick for _,_,save in points(0,set()) for tick,(_,r) in save.items()]
    print(len(leads),min(leads),max(leads),flush=True)
    assert len(leads)==115
    with patch.multiple(capture,ROOT=ROOT,points=points):
        capture.capture(0)
