"""CL1446. Recover each alternative pitch proposal and match the original arms."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import recovery_fit as candidate, renew_motion_score as checks, renew_lift as learned
from .recovery_fit import ROOT
from .renew_motion_score import prior,screen,PANELS


def audit(panel):
    w = np.array([json.loads(learned.MODEL.read_text())['w']])
    def follow(model,clock,body,u,v,ratio,speed):
        return learned.renewal(w,*clock,np.array(body),u[None],v[None])[0]
    with (candidate.setting(),patch.multiple(checks,ROOT=ROOT,follow=follow)):
        checks.audit(panel,'vision')


def gate(a,b,paired):
    return (a['hits']>=b['hits'] and all(x>=y for x,y in zip(a['reached'][1:3],b['reached'][1:3],strict=True))
            and paired['tail'][0]<=paired['tail'][1]
            and all(paired[k]['learner']['fast']<paired[k]['reset']['fast'] for k in ('measured','issued')))


def main():
    t = process_time()
    src = checks.ROOT/'results.json'
    files = {src,Path(candidate.__file__),Path(__file__),Path(candidate.__file__).with_suffix('.cjs'),
             ROOT/'PROTOCOL.md',*map(Path,json.loads(src.read_text())['pins'])}
    data,cpu = {},0.
    for panel in PANELS:
        stats,x,c = prior.fixed.load(ROOT/panel/'vision',files)
        cpu += c
        reusable,y,_ = prior.fixed.load(checks.ROOT/panel/'vision',files)
        original,z,_ = prior.fixed.load(screen.PANELS[panel]/'vision',files)
        stats.update(checks.behavior(stats,x))
        changes = {k:checks.first_change(r,y[k]) for k,r in x.items() if not r['offer']}
        paired = prior.fixed.contrast(stats,reusable,x,y)
        control = prior.fixed.contrast(stats,original,x,z)
        data[panel] = dict(active=stats,first_change=changes,versus_reuse=paired,versus_original=control,
                           passes=gate(stats,reusable,paired))
        print(panel,stats['hits'],stats['reached'],stats['room'],stats['opening'],stats['triples'])
    d = dict(results=data,gate=all(v['passes'] for v in data.values()),cpu=cpu+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['gate'],d['cpu'])


if __name__=='__main__':
    if len(sys.argv)==1:
        main()
    else:
        audit(sys.argv[1])
