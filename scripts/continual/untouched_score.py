"""CL1419. Separate missing optical evidence from errors after activation."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import untouched as run, wrist_start_score as prior
from .untouched import ROOT
from .wrist_start_score import old,score,cover


def audit():
    with patch.multiple(prior,run=run,ROOT=ROOT),patch.object(run,'MODEL',run.learner.MODEL,create=True):
        prior.audit('vision')


def inspect(row,n):
    held = [d for d in row['detections'] if d['gate']['read']<0]
    falling = [d for d in row['detections'] if 0<=d['gate']['read']<=.20]
    def visibility(window):
        return [len(window),sum(bool(d['ball']) for d in window),sum(bool(d['face']) for d in window),
                sum(bool(d['wrist'] and d['wrist']['ball']) for d in window),
                sum(bool(d['face'] and d['ball'] and d['wrist'] and d['wrist']['ball']) for d in window)]
    t = next((q['obs']['now'] for q in row['trace'] if q['started']),None)
    if t is None:
        reason = 'inactive'
    elif n:
        reason = 'powered'
    elif len(row['contacts'])<2:
        reason = 'miss'
    else:
        reason = 'low' if row['contacts'][1]['rise']<.045 else 'speed'
    return dict(time=t,outcome=reason,held=visibility(held),falling=visibility(falling),
                error=row['estimate']-row['angle'],height=row['release_z'])


def load(folder,files):
    a,x,c = old.load(folder,files)
    a['diagnostics'] = {i:inspect(t,a['runs'][i]) for i,t in x.items()}
    a['rooms'] = []
    for g in range(4):
        rows = [a['diagnostics'][i] for i,t in x.items() if t['g']==g]
        fields = {k:np.sum([r[k] for r in rows],0).tolist() for k in ('held','falling')}
        reasons = {k:sum(r['outcome']==k for r in rows) for k in ('inactive','powered','low','speed','miss')}
        a['rooms'].append(dict(**fields,**reasons,initial=rows[0]['error']))
    real = cover.compare(subprocess.check_output(['git','show',cover.lens.DESK]))
    samples = sum((cover.simulation(folder/'local'/f'part-{g}.json.gz') for g in range(4)),[])
    a['coverage'] = cover.summarize(samples,real)
    a['opening'] = [a['runs'][i] for i,t in x.items() if not t['offer']]
    return a,x,c


def contrast(a,b,x,y):
    assert list(x)==list(y)
    for i,t in x.items():
        assert all(t[k]==y[i][k] for k in ('angle','offer','level','release_z','mode','flex','sign'))
    pairs = score.paired.panel(x,y)
    def motion(field):
        return {k:score.paired.totals([r['matched'][k][field] for r in pairs['data']])
                for k in ('learner','reset')} if pairs['data'] else None
    ix = [i for i in x if all(s['tails'][i] and 'measured_path' in s['tails'][i] for s in (a,b))]
    tail = [float(np.median([s['tails'][i]['measured_path'] for i in ix])) for s in (a,b)] if ix else []
    gaps = {k:[i for i,n in a['runs'].items() if (n-b['runs'][i])*sign>0] for k,sign in [('gain',1),('loss',-1)]}
    return dict(measured=motion('measured'),issued=motion('issued'),skipped=pairs['skip'],tail=tail,matched=ix,**gaps)


def main():
    t = process_time()
    src = run.learner.ROOT/'results.json'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(run.__file__),*map(Path,json.loads(src.read_text())['pins'])}
    a,x,c = load(ROOT/'vision',files)
    b,y,_ = load(run.learner.ROOT/'vision',files)
    for i,r in x.items():
        assert r['framing']==run.fixed()
        if not r['offer']:
            assert all(r[k]==y[i][k] for k in ('x','cue','prefix','warm','idle'))
        if y[i]['framing']['applied']==0:
            assert dict(r,framing=y[i]['framing'])==y[i]
    comp = contrast(a,b,x,y)
    d = dict(fixed=a,guided=b,contrast=comp,cpu=c+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(a['room'],b['room'],a['missed'],comp['gain'],comp['loss'],d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit()
    else:
        main()
