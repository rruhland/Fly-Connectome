"""CL1414. Independent forecast, release coverage and matched behavior."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import fixed_handle as run, steady_grip_score as parent, release_path as cover
from .fixed_handle import ROOT,MODES
from .steady_grip_score import old,reference,score,pose


def forecast(history,r,model,mode):
    if mode=='posterior':
        return parent.forecast(history,r,model)
    anchor = reference.forecast(history,r,model)
    pairs = []
    for i,h in enumerate(history):
        label = h['lesson']['adjusted']
        if label is None:
            continue
        pitch = pose.pitch(h)
        q = pitch if pitch is not None else sum(h['prefix']['origin'])
        x = reference.forecast(history[:i],h,model)['estimate']
        pairs.append((x,label-q-x))
    if mode=='vision' or not pairs:
        return anchor
    a = anchor['estimate']
    x,y = np.array(pairs).T
    if mode=='mean':
        shift = np.mean(y)
    else:
        values = []
        for common,local,noise in ((3.4,.6,1.4),(.8,3.3,1.4),(.8,.6,3.6)):
            def cov(delta):
                return common**2+local**2*np.exp(-delta**2/8)
            l = np.linalg.cholesky(cov(x[:,None]-x)+np.eye(len(x))*noise**2)
            values.append(np.linalg.solve(l,cov(a-x))@np.linalg.solve(l,y))
        shift = np.mean(values)
    return dict(estimate=float(a+shift),source=None,method='posterior')


def audit(mode):
    def expected(history,r,model):
        return forecast(history,r,model,mode)
    with (run.condition(mode),patch.object(reference.panel.ref.original.height,'forecast',expected),
          patch.multiple(score.study,ROOT=ROOT/mode,check=score.check)):
        score.study.audit('local')


def main():
    start = process_time()
    src = ROOT.parent/'cl1412_steady_grip/results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.image_shift.__file__),Path(cover.__file__),
             ROOT/'PROTOCOL.md',src,*map(Path,json.loads(src.read_text())['pins'])}
    raw = subprocess.check_output(['git','show',cover.lens.DESK])
    real = cover.compare(raw)
    stats,traces,comparisons,cpu = {},{},{},0.
    for name in MODES:
        s,x,c = old.load(ROOT/name,files)
        cpu += c
        traces[name] = x
        s['used'] = [i for i,r in x.items() if r['cue']['method']=='posterior']
        assert bool(s['used'])==(name!='vision')
        samples = sum((cover.simulation(ROOT/name/'local'/f'part-{g}.json.gz') for g in range(4)),[])
        s['coverage'] = cover.summarize(samples,real)
        s['groups'] = [[sum(s['runs'][seed] for seed,r in x.items() if r['offer'] in js and r['g'] in gs)
                        for js in ([0,1,2],[3,4,5],[6,7])] for gs in ([0,1],[2,3])]
        stats[name] = s
        print(name,s['hits'],s['groups'],s['reached'],flush=True)
        if name!='posterior':
            comparisons[name] = old.compare(stats['posterior'],s,traces['posterior'],x)
    d = dict(stats=stats,comparisons=comparisons,source=cover.lens.DESK,desk_hash=sha256(raw).hexdigest(),
             cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
