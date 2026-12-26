"""CL1434. Check active motion and distinguish energy from leaving the blade."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import lively_surface as trial, as_placed_score as prior
from .lively_surface import ROOT,MODES,base


def failure(r,n):
    """First encounter that failed the powered-run definition."""
    index = n+1
    if len(r['contacts'])<=index:
        return r['end']
    hit = r['contacts'][index]
    slow = hit['speed']<=.05
    low = hit['rise']<.045
    assert low or slow
    return 'both' if slow and low else 'slow' if slow else 'low'


def compare(a,x,b,y):
    assert list(x)==list(y)
    by_level = dict(zip(base.LEVEL,trial.LEVEL,strict=True))
    for i,r in x.items():
        s = y[i]
        assert all(r[k]==s[k] for k in ('angle','offer','mode','sign','flex','swap','release_z','g','framing'))
        assert by_level[s['level']]==r['level']
        if r['offer']==0:
            assert all(r[k]==s[k] for k in ('warm','idle','x','prefix','local_body','cue','estimate'))
            # The first contact precedes any different ball feedback.
            assert all(r['contacts'][0][k]==s['contacts'][0][k] for k in ('time','speed','radius','z'))
    def grade(stats,rows):
        n = stats['runs']
        ends = {i:failure(r,n[i]) for i,r in rows.items()}
        return dict(ends=ends,opening=Counter(ends[i] for i in n if n[i]==0),
                    after=Counter(ends[i] for i in n if n[i]>0),
                    second=sum(len(r['contacts'])>1 for r in rows.values()),
                    any=sum(len(r['contacts'])>=3 for r in rows.values()),
                    first_rise=float(np.median([r['contacts'][0]['rise'] for r in rows.values()])),
                    reach=stats['reached'],hits=stats['hits'],room=stats['room'])
    delta = {i:a['runs'][i]-b['runs'][i] for i in x}
    return dict(higher=grade(a,x),original=grade(b,y),delta=delta,
                passes=a['reached'][1]>b['reached'][1] and a['reached'][2]>0)


def main():
    t = process_time()
    src = base.ROOT/'results.json'
    prior_data = json.loads(src.read_text())
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__),*map(Path,prior_data['pins'])}
    for path,h in prior_data['pins'].items():
        assert sha256(Path(path).read_bytes()).hexdigest()==h,path
    data,traces,comparison,cpu = {},{},{},0.
    for mode in MODES:
        a,x,c = prior.fixed.load(ROOT/mode,files)
        cpu += c
        b,y,_ = prior.fixed.load(base.ROOT/mode,files)
        assert b['hits']==prior_data['stats'][mode]['hits']
        assert {str(i):n for i,n in b['runs'].items()}==prior_data['stats'][mode]['runs']
        a['profiles'] = [len({tuple(r['local_body']) for r in x.values() if r['g']==g}) for g in range(4)]
        assert (a['profiles']==[1]*4)==(mode=='frozen')
        data[mode],traces[mode] = a,x
        comparison[mode] = compare(a,x,b,y)
        print(mode,a['hits'],a['reached'],a['room'],a['stage'],a['opening'])
    for i,r in traces['vision'].items():
        if not r['offer']:
            assert r==traces['frozen'][i]
    paired = prior.fixed.contrast(*(data[m] for m in MODES),*(traces[m] for m in MODES))
    out = dict(stats=data,contrast=paired,physics=comparison,cpu=cpu+process_time()-t,
               pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        with trial.condition(),patch.multiple(prior,ROOT=ROOT,MODES=MODES):
            prior.audit(sys.argv[1])
    else:
        main()
