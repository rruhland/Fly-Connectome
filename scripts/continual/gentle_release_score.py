"""CL1467. Verify matched spinning and initially still balls under fresh feedback."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import gentle_release as trial, renew_motion_score as control
from .gentle_release import ROOT,base


def matched(a,b):
    """Same stationary observations, joint movement and incoming collision."""
    assert all(a[k]==b[k] for k in ('x','warm','idle','prefix','local_body','cue','estimate'))
    first,other = a['contacts'][0],b['contacts'][0]
    assert all(first[k]==other[k] for k in ('time','speed','radius','z'))
    assert abs(first['outgoing'][1]-other['outgoing'][1])>.01
    n = 0
    for x,y in zip(a['trace'],b['trace']):
        if x['obs']['now']>=first['time']-1.e-9:
            break
        assert x==y
        n += 1
    return n


def endings(s,traces):
    out = {}
    for i,r in traces.items():
        n = s['runs'][i]
        k = str(n)
        h = r['contacts'][n+1:]
        reason = ('rise' if h[0]['rise']<.045 else 'speed') if h else str(r['end'])
        z = out.setdefault(k,{})
        z[reason] = z.get(reason,0)+1
    return out


def group(s,x):
    runs = list(s['runs'].values())
    s.update(control.behavior(s,x),eight=sum(n>=8 for n in runs),
             zero=runs.count(0),endings=endings(s,x))
    return s


def main():
    start = process_time()
    ref = base.ROOT/'results.json'
    files = {ref,ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__),Path(control.__file__),
             *map(Path,json.loads(ref.read_text())['pins'])}
    results,cpu = {},0.
    for panel in base.PANELS:
        comparison,x = {},{}
        for mode in base.MODES:
            a,t,c = control.prior.fixed.load(ROOT/panel/mode,files)
            b,y,_ = control.prior.fixed.load(base.ROOT/panel/mode,files)
            cpu += c
            group(a,t)
            group(b,y)
            assert len(t)==len(y)==32
            assert (a['profiles']==[1]*4)==(mode=='frozen')
            prefix = {}
            for i,r in t.items():
                drift,spin = trial.launch(i)
                raw,old = trial.ORIGINAL(i)
                assert drift==raw and not spin.any() and abs(old[0])>=17
                if not r['offer']:
                    prefix[i] = matched(r,y[i])
                    assert prefix[i]>0
                    if mode=='frozen':
                        assert r==x['vision'][i]
            assert len(prefix)==4
            comp = control.prior.fixed.contrast(a,b,t,y)
            comparison[mode] = dict(still=a,spinning=b,prefix=prefix,contrast=comp)
            x[mode] = t
            print(panel,mode,a['hits'],a['reached'],a['opening'],a['room'],a['endings'],flush=True)
        paired = control.prior.fixed.contrast(*(comparison[m]['still'] for m in base.MODES),
                                              *(x[m] for m in base.MODES))
        results[panel] = dict(comparisons=comparison,paired=paired)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    out = dict(results=results,cpu=cpu+process_time()-start,pins=pins)
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    print(out['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        with trial.setting(),patch.object(control,'ROOT',ROOT):
            control.audit(*sys.argv[1:])
    else:
        main()
