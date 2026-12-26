"""CL1276. Reconstruct each setup lesson and verify the full motion readout."""
from pathlib import Path
import json
from time import process_time
from unittest.mock import patch

import numpy as np
from . import elbow_play_score as previous, fitted_play as run, blade_learning_score as calibration
from .fitted_play import ROOT,ROLES,learn
from .elbow_play_score import paired,linear,sim,earlier


def combined(prefix,origin,bank,h):
    note = prefix[-1]['readout']
    assert note['local'] and 'early' not in note
    # Shift the mean of the four speed responses, retaining their differences.
    response = prefix[0]['response']
    taps = np.pad(bank-bank.mean(axis=0),((0,0),(0,len(response)-bank.shape[1])))+response
    p,a = paired.standard(prefix,origin,taps,h)
    # Restore older measurements outside the original eight-interval window.
    dz = np.diff(np.array([t["encoder"] for t in prefix])@linear.LEVER)[-30:]
    extra = np.r_[0.,dz[:-8],0.]
    values = np.interp(h-.5-np.arange(len(response)),np.arange(-len(dz)-1,-7),extra,
                       left=0.,right=0.)
    p[1:] += 30*(taps@values)
    return p,a


def velocity(modes):
    # Independently integrate each modal displacement for a unit ramp.
    t = np.arange(31)/30
    step = np.ones_like(t)
    for w,d,g in modes:
        free = np.exp(-d*t)*np.sin(w*t)/w
        step[1:] -= 30*g*np.diff(free)
    return np.diff(np.r_[0.,step[1:],1.])


def verify(g):
    start = process_time()
    read = sim.play.read
    donor = read(run.previous.path(g^1))[0]
    def fit(r):
        return learn.setup(r['warm'],r['calibration'],r['delay_ms']).model()
    def annotated(path):
        rows = read(path)
        if path==run.path(g):
            for k in ROLES:
                active = [r for r in rows if r['role']==k]
                modes = fit(donor if k=='wrong' else active[0])
                for r in active:
                    np.testing.assert_allclose(modes,r['blade_fit'],rtol=0.,atol=1.e-9)
                    r['trace'][0]['response'] = velocity(modes).tolist()
        return rows
    with (patch.object(sim.play,'read',annotated),patch.object(paired,'combined',combined),
          patch.multiple(previous,run=run,ROLES=ROLES)):
        result = previous.verify(g)
    return (*result[:-1],process_time()-start)


def main():
    src = calibration.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             Path(previous.__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins']),
             *[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(online=run.previous),'blend')
    with (patch.multiple(previous,ROOT=ROOT,ROLES=ROLES,run=run),patch.object(run,'prior',run.previous)):
        previous.finish()


if __name__=='__main__':
    main()
