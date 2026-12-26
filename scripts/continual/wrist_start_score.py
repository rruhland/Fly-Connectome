"""CL1418. Audit initial visual estimate and subsequent changes in full feedback."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import wrist_start as run, still_start_score as base
from .wrist_start import ROOT, MODES
from .still_start_score import reference,score,views,old,cover,parent


def audit(mode):
    teacher = json.loads(run.MODEL.read_text())
    x = np.array([r['x'] for r in teacher['training']])
    y = np.array([r['y'] for r in teacher['training']])
    z = (x-x.mean(0))/x.std(0)
    w = np.linalg.lstsq(np.vstack([z,2*np.eye(6)]),np.r_[y-y.mean(),np.zeros(6)],rcond=None)[0]

    def predict(history,r,model):
        first = (history[0] if history else r)['x']['wrist']
        value = float(y.mean()+((first-x.mean(0))/x.std(0))@w) if first else 0.
        with patch.object(views.start,'infer',lambda *_:dict(estimate=value)):
            return parent.forecast(history,r,model,mode)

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
    with (run.condition(mode) as player,patch.object(span,'check',recover),
          patch.object(player.changing_clock.clock.prior,'infer',stationary_age),
          patch.object(reference.panel.ref.original.height,'forecast',predict),
          patch.multiple(score.study,ROOT=ROOT/mode,check=score.check)):
        score.study.audit('local')


def compare(a,b,x,y):
    assert list(x)==list(y)
    for i,r in x.items():
        assert all(r[k]==y[i][k] for k in ('framing','angle','offer','level','release_z','mode','flex','sign'))
    paired = score.paired.panel(x,y)
    motion = score.paired.summarize(paired['data'])
    idx = [i for i in x if all(s['tails'][i] and 'measured_path' in s['tails'][i] for s in (a,b))]
    tail = [float(np.median([s['tails'][i]['measured_path'] for i in idx])) for s in (a,b)]
    gaps = {k:[i for i,n in a['runs'].items() if (n-b['runs'][i])*sign>0] for k,sign in [('gain',1),('loss',-1)]}
    return dict(motion=motion,matched=idx,tail=tail,**gaps)


def main():
    t = process_time()
    sources = [run.passive.ROOT/'results.json',run.MODEL]
    files = {Path(run.__file__),Path(__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(p) for s in sources for p in json.loads(s.read_text())['pins'])}
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    real = cover.compare(raw)
    stats,traces,cpu = {},{},0.
    for name in MODES:
        a,x,c = old.load(ROOT/name,files)
        cpu += c
        b,y,_ = old.load(run.passive.ROOT/name,files)
        d,z,_ = old.load(run.passive.source.ROOT/name,files)
        a['used'] = [i for i,r in x.items() if r['cue']['method']=='posterior']
        assert bool(a['used'])==(name=='posterior')
        a['groups'] = [[sum(a['runs'][i] for i,r in x.items() if r['offer'] in js and r['g'] in gs)
                        for js in ([0,1,2],[3,4,5],[6,7])] for gs in ([0,1],[2,3])]
        samples = sum((cover.simulation(ROOT/name/'local'/f'part-{g}.json.gz') for g in range(4)),[])
        a['coverage'] = cover.summarize(samples,real)
        checks = {}
        for i,r in x.items():
            assert not r['calibration'] and not r['wrist_marks'] and r['start_response'] is None
            assert r['delay_ms']==40 and r['wrist_ms']==50
            assert r['x']['views'] is None and not r['x']['q']
            if r['offer']==0:
                assert all(r[k]==y[i][k] for k in ('warm','idle','x'))
                assert len(r['warm'])==1 and not any(any(p['issued']) for p in r['warm']+r['idle'])
                checks[i] = dict(prep=base.preparation(r),hits=a['runs'][i],estimate=r['estimate'])
        stats[name] = dict(play=a,checks=checks,active=compare(a,d,x,z),passive=compare(a,b,x,y))
        traces[name] = x
        print(name,a['hits'],a['groups'],a['reached'],flush=True)
    contrast = old.compare(*(stats[k]['play'] for k in MODES),*(traces[k] for k in MODES))
    d = dict(stats=stats,contrast=contrast,cpu=cpu+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
