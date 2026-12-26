"""CL1471. Check each matched control and compare displaced prior wins."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import posture_control as trial, second_impulse_score as earlier
from .posture_control import ROOT,PANEL,MODES,pilot
from .second_impulse_score import control,prior


def independently(mode,g):
    if mode=='constant':
        return [0,*([-1]*8)]
    panel = pilot.ROOT/'still'/PANEL/'vision/local'
    with gzip.open(panel/f'part-{g^1}.json.gz') as f:
        rows = json.load(f)
    return [earlier.estimate(rows[:j]) for j in range(9)]


def audit(mode):
    parent = control.prior.parent
    original = parent.forecast
    state = {}
    def forecast(history,r,model,kind):
        cue = original(history,r,model,kind)
        n = len(history)
        memory = state['memory']
        memory.index = n
        if n==0:
            state['expected'] = independently(mode,state['group'])
        value = state['expected'][n]
        np.testing.assert_allclose(memory.read(),value,atol=1.e-12,rtol=0)
        return dict(cue,estimate=cue['estimate']+value)
    with (trial.setting(mode,state),patch.object(control,'ROOT',ROOT/mode),
          patch.object(parent,'forecast',forecast)):
        control.audit(PANEL,'vision')


def main():
    start = process_time()
    src = pilot.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__),Path(earlier.__file__),
             *map(Path,json.loads(src.read_text())['pins'])}
    paths = dict(local=pilot.ROOT/'still',unchanged=pilot.prior.ROOT)
    paths.update({k:ROOT/k for k in MODES})
    scores,traces,cpu = {},{},0.
    for k,path in paths.items():
        a,x,c = control.prior.fixed.load(path/PANEL/'vision',files)
        prior.group(a,x)
        for i,r in x.items():
            if k!='local' and not r['offer']:
                assert r==traces['local'][i]
        assert len(a['runs'])==32 and a['waits']==0
        if k in MODES:
            cpu += c
        scores[k],traces[k] = a,x
        print(k,a['hits'],a['reached'],a['room'],a['opening'],a['stage'],flush=True)
    pairs = {}
    for k in MODES:
        pairs[k] = {}
        for left,right in (('local',k),(k,'unchanged')):
            a,b = scores[left],scores[right]
            d = control.prior.fixed.contrast(a,b,traces[left],traces[right])
            delta = np.subtract(a['room'],b['room'])
            d['omitting'] = (delta.sum()-delta).tolist()
            pairs[k][left] = d
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    out = dict(scores=scores,comparisons=pairs,cpu=cpu+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    audit(sys.argv[1]) if len(sys.argv)>1 else main()
