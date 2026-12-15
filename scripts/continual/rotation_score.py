"""CL059. Estimate the potential benefit of counter-rotation before learning."""
import numpy as np
from pathlib import Path

from .blade_rotation import ROOT, ANGLES, _read, _write, digest

PANELS = dict(rapid=slice(0,61),earlier=slice(61,148),later=slice(148,None),main=slice(61,None))


def load():
    tapes = None
    win,stress,stats = [],[],[]
    for i,angle in enumerate(ANGLES):
        m = _read(ROOT/f'rotation-{i}.json')
        assert all(digest(k)==v for k,v in m['pins'].items())
        assert m['angle']==angle
        with np.load(ROOT/f'rotation-{i}.npz') as f:
            if tapes is None:
                tapes = f['tape']
            np.testing.assert_array_equal(tapes,f['tape'])
            win.append(f['win'])
            stress.append(f['stress'])
        stats.append(m)
    win,stress = np.stack(win,1),np.stack(stress,1)
    assert win.shape==(203,3,3) and not (stress&~win[:,:,:,None]).any()
    assert np.abs(tapes).max()<=.8
    return win,stress.all(-1),stats


def compare(y):
    matched = np.diagonal(y,axis1=1,axis2=2)
    wrong = y[:,[0,1,2],[0,2,1]]
    constants = y.sum((0,1))
    return dict(counts=y.sum(0).tolist(),constant=constants.tolist(),
                matched=int(matched.sum()),wrong=int(wrong.sum()),
                gain=int(matched.sum()-constants.max()),
                added=(matched&~y[:,:,0]).sum(0).tolist(),lost=(~matched&y[:,:,0]).sum(0).tolist())


def report():
    win,paired,meta = load()
    scores = {k:dict(legal=compare(win[v]),paired=compare(paired[v])) for k,v in PANELS.items()}
    main = scores['main']
    files = [Path(__file__).resolve().relative_to(Path.cwd())]+[ROOT/f'rotation-{i}.json' for i in range(3)]
    return dict(scores=scores,cpu=sum(m['cpu'] for m in meta),trials=win.size+2*int(win.sum()),
                advance=main['legal']['gain']>=0 and main['paired']['gain']>=12,
                pins={str(f):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['advance'],d['cpu'],d['trials'])
    for name,s in d['scores'].items():
        print(name,s['legal']['gain'],s['paired'])
