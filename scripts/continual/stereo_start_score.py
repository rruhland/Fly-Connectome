"""CL1424. Reconstruct paired calibration from archived public marks."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import stereo_start as run, as_placed_score as prior, sparse_camera_score as slow
from .stereo_start import ROOT,MODES
from .as_placed_score import fixed


def audit(mode):
    teacher = json.loads(run.MODEL.read_text())
    x = np.array([r['wrist']+r['external'] for r in teacher['training']])
    y = np.array([r['y'] for r in teacher['training']])
    z = (x-x.mean(0))/x.std(0)
    w = np.linalg.lstsq(np.vstack([z,2*np.eye(11)]),np.r_[y-y.mean(),np.zeros(11)],rcond=None)[0]
    original = prior.parent.forecast
    def predict(history,r,model,k):
        first = (history[0] if history else r)['x']
        external,wrist = first['external'],first['wrist']
        assert external and wrist
        value = float(y.mean()+((np.r_[wrist,external]-x.mean(0))/x.std(0))@w)
        with patch.object(prior.views.start,'infer',lambda *_:dict(estimate=value)):
            return original(history,r,model,k)
    proxy = SimpleNamespace(learner=run.base.learner,source=run.base.source,condition=lambda _:run.condition(mode))
    with (patch.multiple(prior,run=proxy,ROOT=ROOT/mode),patch.object(prior.parent,'forecast',predict),
          patch.object(slow.pilot,'diagnostic',slow.diagnostic) if mode=='slow' else nullcontext()):
        prior.audit('vision')


def main():
    t = process_time()
    sources = [run.MODEL,run.slow.ROOT/'results.json']
    files = {Path(__file__),Path(run.__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(k) for s in sources for k in json.loads(s.read_text())['pins'])}
    observed = {r['seed']:r for r in json.loads(run.MODEL.read_text())['tests']['placed']}
    stats = {}
    cpu = 0.
    for mode in MODES:
        a,x,c = fixed.load(ROOT/mode/'vision',files)
        cpu += c
        src = run.base if mode=='usual' else run.slow
        b,y,_ = fixed.load(src.ROOT/'vision',files)
        for i,r in x.items():
            if r['offer']:
                assert 'external' not in r['x']
                continue
            assert r['x']==dict(y[i]['x'],external=observed[i]['external'])
            assert abs(r['estimate']-observed[i]['pred']['both'])<1.e-8
            assert r['warm']==y[i]['warm'] and r['idle']==y[i]['idle']
            if mode=='slow':
                assert r['prefix']==usual[i]['prefix']
        summary = dict(play=a,wrist=fixed.contrast(a,b,x,y))
        if mode=='usual':
            usual = x
            d,z,_ = fixed.load(run.base.ROOT/'zero',files)
            summary['zero'] = fixed.contrast(a,d,x,z)
        stats[mode] = summary
        print(mode,a['room'],a['opening'],a['missed'],a['reached'])
    result = dict(stats=stats,cpu=cpu+process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
