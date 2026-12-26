"""CL1420. Verify stationary alignment, joint experience and matched deployments."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import as_placed as run, untouched_score as fixed
from .as_placed import ROOT, MODES
from .still_start_score import reference,score,views,parent


def audit(mode):
    teacher = json.loads(run.learner.MODEL.read_text())
    x = np.array([r['x'] for r in teacher['training']])
    y = np.array([r['y'] for r in teacher['training']])
    z = (x-x.mean(0))/x.std(0)
    w = np.linalg.lstsq(np.vstack([z,2*np.eye(6)]),np.r_[y-y.mean(),np.zeros(6)],rcond=None)[0]

    def predict(history,r,model):
        first = (history[0] if history else r)['x']['wrist']
        value = float(y.mean()+((first-x.mean(0))/x.std(0))@w) if first and mode!='zero' else 0.
        with patch.object(views.start,'infer',lambda *_:dict(estimate=value)):
            return parent.forecast(history,r,model,'vision')

    def stationary_age(coords,images):
        assert len(coords)==1 and not images
        return 40
    # JSON writes an all-zero rest reference as integers. CL1181 accumulates
    # fractional degree increments in-place, so give it a floating copy.
    from . import ready_span_score as span
    original = span.check
    def recover(r,prior):
        trace = prior['trace']
        end = dict(trace[-1],issued=list(map(float,trace[-1]['issued'])))
        return original(r,dict(prior,trace=[*trace[:-1],end]))
    def verify(*args):
        with patch.object(run.source.player,'MODE','frozen' if mode=='frozen' else 'local'):
            score.check(*args)
    with (run.condition(mode) as player,patch.object(span,'check',recover),
          patch.object(player.changing_clock.clock.prior,'infer',stationary_age),
          patch.object(reference.panel.ref.original.height,'forecast',predict),
          patch.multiple(score.study,ROOT=ROOT/mode,check=verify)):
        score.study.audit('local')


def main():
    t = process_time()
    src = fixed.ROOT/'results.json'
    files = {Path(run.__file__),Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    training = {r['seed'] for r in json.loads(run.learner.MODEL.read_text())['training']}
    stats,traces,cpu = {},{},0.
    for mode in MODES:
        a,x,c = fixed.load(ROOT/mode,files)
        cpu += c
        assert not training.intersection(x)
        for i,r in x.items():
            assert r['framing']==run.untouched.fixed()
            assert r['x']['views'] is None and not r['x']['q'] and not r['calibration']
            if not r['offer']:
                assert len(r['warm'])==1 and not any(any(p['issued']) for p in r['warm']+r['idle'])
                if mode=='zero':
                    assert r['estimate']==0.
            if mode!='vision':
                v = traces['vision'][i]
                if not r['offer']:
                    assert all(r[k]==v[k] for k in ('x','warm','idle'))
                    if mode=='frozen':
                        assert r==v
        groups = {}
        for label,rooms in [('change',(0,2)),('fixed',(1,3))]:
            out = []
            for js in ([0,1,2],[3,4,5],[6,7]):
                ids = [i for i,r in x.items() if r['offer'] in js and r['g'] in rooms]
                out.append(dict(hits=sum(a['runs'][i] for i in ids),
                                mae=float(np.mean([abs(a['diagnostics'][i]['error']) for i in ids]))))
            groups[label] = out
        a['phases'] = groups
        a['profiles'] = [len({tuple(r['local_body']) for r in x.values() if r['g']==g}) for g in range(4)]
        assert (a['profiles']==[1]*4)==(mode=='frozen')
        stats[mode],traces[mode] = a,x
        print(mode,a['hits'],a['room'],a['opening'],a['missed'],flush=True)
    comp = {m:fixed.contrast(stats['vision'],stats[m],traces['vision'],traces[m]) for m in MODES[1:]}
    d = dict(stats=stats,comparisons=comp,cpu=cpu+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
