"""CL1416. Verify passive startup and compare with active memory and alignment."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import still_start as run, fixed_handle_score as parent, camera_carry_score as views
from .fixed_handle_score import old,reference,score,cover
from .still_start import ROOT,MODES


def audit(mode):
    def predict(history,r,model):
        with patch.object(views.start,'infer',run.zero):
            return parent.forecast(history,r,model,mode)
    def stationary_age(coords,images):
        assert len(coords)==1 and not images
        return 40
    with (run.condition(mode) as player,
          patch.object(player.changing_clock.clock.prior,'infer',stationary_age),
          patch.object(reference.panel.ref.original.height,'forecast',predict),
          patch.multiple(score.study,ROOT=ROOT/mode,check=score.check)):
        score.study.audit('local')


def preparation(r):
    warm = r['warm']
    prep = warm+r['idle']+r['prefix']['prep']
    path = {}
    for k in ('issued','measured'):
        q = np.array([p[k] for p in prep])
        path[k] = float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
    return dict(steps=len(warm),**path)


def main():
    t = process_time()
    src = run.source.ROOT/'results.json'
    files = {Path(run.__file__),Path(__file__),src,ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    assert sha256(raw).hexdigest()==json.loads(src.read_text())['desk_hash']
    real = cover.compare(raw)
    stats,traces,cpu = {},{},0.
    for name in MODES:
        a,x,c = old.load(ROOT/name,files)
        cpu += c
        b,y,_ = old.load(run.source.ROOT/name,files)
        a['used'] = [i for i,r in x.items() if r['cue']['method']=='posterior']
        assert bool(a['used'])==(name=='posterior')
        a['groups'] = [[sum(a['runs'][i] for i,r in x.items() if r['offer'] in js and r['g'] in gs)
                        for js in ([0,1,2],[3,4,5],[6,7])] for gs in ([0,1],[2,3])]
        samples = sum((cover.simulation(ROOT/name/'local'/f'part-{g}.json.gz') for g in range(4)),[])
        a['coverage'] = cover.summarize(samples,real)
        checks = {}
        for i,r in x.items():
            assert all(r[k]==y[i][k] for k in ('framing','angle','offer','level','release_z','mode','flex','sign'))
            assert not r['calibration'] and not r['wrist_marks'] and r['start_response'] is None
            assert r['delay_ms']==40 and r['wrist_ms']==50
            assert r['x']['views'] is None and len(r['x']['q'])==0
            if r['offer']==0:
                assert len(r['warm'])==1 and len(y[i]['warm'])==110
                assert abs(r['estimate'])<1.e-8
                assert not any(any(p['issued']) for p in r['warm']+r['idle']+r['prefix']['prep'])
                checks[i] = dict(passive=preparation(r),active=preparation(y[i]))
        matched = score.paired.summarize(score.paired.panel(x,y)['data'])
        gaps = {k:[i for i,n in a['runs'].items() if (n-b['runs'][i])*sign>0] for k,sign in [('gain',1),('loss',-1)]}
        stats[name] = dict(play=a,checks=checks,active=matched,**gaps)
        traces[name] = x
        print(name,a['hits'],a['groups'],a['reached'],gaps,flush=True)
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
