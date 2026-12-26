"""CL1362. Independent command checks plus measured motion and held controls."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import span_motor as run, coast_play as control, short_follow_score as old
from . import flight_credit_score as results
from .span_motor import ROOT,fit
from .short_follow_score import panel,body,sim,report


def check(rows,g,policy):
    make = old.fit.make
    region = fit.bounds()
    def restrict(motor):
        previous = np.zeros((1,3))
        read = make(motor)
        def change(w,h,ratio,speed,a,o,u,v):
            nonlocal previous
            d = read(w,h,ratio,speed,a,o,u,v)
            if run.MODE=='practice':
                d = fit.project(d,v,previous,region)
                previous = v
            return d
        return change
    # The parent verifier instantiates one readout for each release.
    with patch.object(old.fit,'make',restrict),patch.object(body.run,'MODE','initial'):
        body.check(rows,g,policy)


def audit(mode):
    replay = SimpleNamespace(**vars(run.panel))
    replay.ROOT,replay.path,replay.setup,replay.__file__ = ROOT,run.path,run.setup,run.__file__
    with (patch.object(run,'MODE',mode),patch.multiple(panel,run=replay,ROOT=ROOT,check=check,fit=run),
          patch.object(old.fit,'MODEL',run.MODEL),patch.object(old.fit.fit,'MODEL',run.MODEL)):
        panel.audit(mode)


def span(r,region):
    start = np.array(r['prefix']['origin'][1:4])
    active = [t for t in r['trace'] if t['started'] and not t['stopped']]
    if not active:
        return None
    u = (np.array([t['issued'][1:4] for t in active])-start)/panel.STEP
    delta,_ = fit.study.windows(u)
    out = (delta<region[0])|(delta>region[1])
    learned = np.array([bool(t['choice'] and t['choice']['alpha'] is not None) for t in active])
    return dict(seed=r['seed'],active=len(u),learned=int(learned.sum()),
                during=int(out[learned].any(axis=1).sum()),after=int(out[~learned].any(axis=1).sum()),
                axes=out.sum(axis=0).tolist())


def main():
    src = control.ROOT/'results.json'
    screen = fit.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,screen,Path(old.__file__),Path(body.__file__),
             *(Path(p) for f in (src,screen) for p in json.loads(f.read_text())['pins'])}
    reference = json.loads(src.read_text())
    traces,waits,groups = {},{},{}
    cpu = 0.
    for name in run.MODES:
        p = ROOT/name/'audit.json'
        if not p.exists():
            audit(name)
        data = json.loads(p.read_text())
        files.add(p)
        for path,digest in data['pins'].items():
            assert sha256(Path(path).read_bytes()).hexdigest()==digest
            files.add(Path(path))
        cpu += data['cpu']
        groups[name] = [dict(r,role=name) for r in data['records']]
        waits[name] = data['waits']
        with patch.object(run,'MODE',name):
            traces.update({(name,t['seed']):t for g in range(4) for t in sim.play.read(run.path(g))})
    start = process_time()
    for name,folder in [('base',control.ROOT/'base'),('follow',run.panel.ROOT/'initial')]:
        groups[name] = reference['groups'][name]
        waits[name] = reference['waits'][name]
        traces.update({(name,t['seed']):t for g in range(4) for t in sim.play.read(folder/f'part-{g}.json.gz')})
    for g in range(4):
        first = run.FIRST+9*g
        a = traces['practice',first]
        for key in groups:
            b = traces[key,first]
            for field in ('prefix','warm','idle','x','cue'):
                assert a[field]==b[field]
            for s,t in zip(a['trace'],b['trace'],strict=True):
                assert s['obs']==t['obs'] and s['encoder']==t['encoder']
                if s['issued']!=t['issued']:
                    break
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    bounds = fit.bounds()
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['weak'] = results.base.count([r for r in rows if traces[name,r['seed']]['level']==min(run.LEVEL)])
        s['span'] = [v for r in rows if (v:=span(traces[name,r['seed']],bounds)) is not None]
        s['total'] = {k:sum(r[k] for r in s['span']) for k in ('active','learned','during','after')}
        if name=='practice':
            assert not s['total']['during']
        print(name,s['all'],s['total'],s['sustained'],flush=True)
    comparisons = [('practice',k) for k in groups if k!='practice']+[('removed','base')]
    contrasts = {a+'_'+b:earlier.study.prior.audit.matched.contrast(a,b,groups,traces,waits)
                 for a,b in comparisons}
    d = dict(groups=groups,statistics=stats,contrasts=contrasts,waits=waits,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
