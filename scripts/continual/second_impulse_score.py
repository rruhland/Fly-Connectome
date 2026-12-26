"""CL1469. Reconstruct every trim from earlier optical observations."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import second_impulse as trial, gentle_release_score as prior
from .second_impulse import ROOT,base
from .gentle_release_score import control


def velocity_change(trace):
    marks = [m for t in trace if t['started'] and not t['stopped'] for m in t['obs']['samples'] if m]
    x = np.array([[m['t'],m['y'],m['vz']] for m in marks]).reshape(-1,3)
    signal = np.nonzero(abs(x[:,2])>.28)[0]
    start = signal[1:][np.diff(np.sign(x[signal,2]))>0]
    if len(start)<2:
        return None
    slopes = []
    for j,k in zip(start[:2],list(start[1:3])+[len(x)]):
        a = x[j:k][x[j:k,0]<=x[j,0]+.125]
        gaps = np.diff(a[:,0])
        if a[-1,0]-a[0,0]<.060 or np.any(gaps<=0) or np.any(gaps>.085):
            return None
        slopes.append(np.polyfit(a[:,0],a[:,1],1)[0])
    return float(slopes[1]-slopes[0])


def estimate(history):
    offsets = [0.]
    for row in history:
        v = velocity_change(row['trace'])
        if v is not None:
            offsets.append(np.clip((np.mean(offsets)+np.rad2deg(v/3))*.5,-2.5,2.5))
    return float(np.mean(offsets))


def audit(family,panel):
    earlier = control.prior.parent
    old = earlier.forecast
    # The archived verifier reissues samples individually. It never calls
    # offer(), so rebuild the actor from previously verified history here.
    instances = []
    class Replay(trial.Calibration):
        def __init__(self):
            super().__init__()
            instances.append(self)
    def forecast(history,r,model,mode):
        anchor = old(history,r,model,mode)
        memory = instances[-1]
        memory.total,memory.count = 0.,1
        for row in history:
            memory.learn(dict(m,y=np.float64(m['y'])) if m else None
                         for t in row['trace'] if t['started'] and not t['stopped']
                         for m in t['obs']['samples'])
        independent = estimate(history)
        np.testing.assert_allclose(memory.read(),independent,rtol=0,atol=1.e-12)
        return dict(anchor,estimate=anchor['estimate']+independent)
    with (trial.setting(family),patch.object(control,'ROOT',ROOT/family),
          patch.object(trial,'Calibration',Replay),patch.object(earlier,'forecast',forecast)):
        control.audit(panel,'vision')


def main(panels):
    start = process_time()
    ref = trial.prior.ROOT/'results.json'
    files = {ref,ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__),Path(prior.__file__),
             *map(Path,json.loads(ref.read_text())['pins'])}
    results,cpu = {},0.
    for family in trial.FAMILIES:
        source = base.ROOT if family=='spin' else trial.prior.ROOT
        results[family] = {}
        for panel in panels:
            a,x,c = control.prior.fixed.load(ROOT/family/panel/'vision',files)
            b,y,_ = control.prior.fixed.load(source/panel/'vision',files)
            cpu += c
            prior.group(a,x)
            prior.group(b,y)
            history = {}
            lessons,offsets = {},{}
            for i,r in x.items():
                previous = history.setdefault(r['g'],[])
                assert len(previous)==r['offer']
                if not previous:
                    assert r==y[i]
                offsets[i] = estimate(previous)
                lessons[i] = velocity_change(r['trace'])
                previous.append(r)
            comp = control.prior.fixed.contrast(a,b,x,y)
            results[family][panel] = dict(active=a,original=b,lessons=lessons,offsets=offsets,contrast=comp)
            print(family,panel,a['hits'],a['reached'],a['room'],a['stage'],len(comp['gain']),len(comp['loss']),flush=True)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    out = dict(results=results,cpu=cpu+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    if len(sys.argv)>2:
        audit(*sys.argv[1:])
    else:
        main(sys.argv[1:] or ['cl1434'])
