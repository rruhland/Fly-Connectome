"""CL1377. Verify the lesson available at each issuance, physics and comparison."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import rebound_play as run, short_follow_score as old, flight_credit_score as results
from .rebound_play import ROOT,fit,memory
from .short_follow_score import panel,body,sim,report
from . import session_play_score as session


def check(rows,g,policy):
    info = json.loads(run.MODEL.read_text())
    assert info==run.policy()
    m = np.array(info['models']['shared' if run.MODE=='shared' else 'context'])
    gain = dict(carry=1,flipped=-1,neutral=0,shared=0)[run.MODE]
    last = fit.DEFAULT
    make = old.fit.make
    for r in rows:
        assert r['material_prior']==last
        theta = m[:44]+np.clip(gain*(last-fit.DEFAULT)/.11,-1.,1.)*m[44:]
        with patch.object(old.fit,'make',lambda _:make(dict(one=theta,pair=theta))):
            body.check([r],g,policy)
        observation = memory.observe(r['detections'],[(t['obs']['now'],t['encoder']) for t in r['trace']])
        assert observation==r['material_lesson']
        if observation is not None:
            a = observation['arc']
            speed = a['speed_mm_s']/1000.
            value = (a['departure']-speed)/(speed-a['approach'])
            assert abs(value-observation['value'])<1.e-12
            last = float(np.clip(observation['value'],.51,.73))


def audit(mode):
    # Dense replay advances the world one read at a time, bypassing the
    # generator's offer() hook. Observe only an already verified release.
    verify = session.audit.audit.verify
    readout = run.readout
    prior = fit.DEFAULT
    def completed(row,step):
        nonlocal prior
        assert prior==row['material_prior']
        verify(row,step)
        lesson = memory.observe(row['detections'],[(t['obs']['now'],t['encoder']) for t in row['trace']])
        assert lesson==row['material_lesson']
        prior = fit.DEFAULT if row['offer']==8 else memory.update(prior,lesson)
    def current(info,name,unused):
        return readout(info,name,prior)
    with (patch.object(run,'MODE',mode),patch.object(body,'run',run),
          patch.object(session.audit.audit,'verify',completed),patch.object(run,'readout',current),
          patch.multiple(panel,run=run,ROOT=ROOT,check=check,fit=run),
          patch.object(old.fit,'MODEL',run.MODEL),patch.object(old.fit.fit,'MODEL',run.MODEL)):
        panel.audit(mode)


def summarize(modes):
    src = fit.ROOT/'results.json'
    files = {Path(__file__),Path(memory.__file__),ROOT/'PROTOCOL.md',src,Path(old.__file__),Path(body.__file__),
             Path(memory.arc.__file__),*map(Path,json.loads(src.read_text())['pins'])}
    traces,waits,groups = {},{},{}
    cpu = 0.
    for name in modes:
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
    for g in range(4):
        seed = run.FIRST+9*g
        a = traces['carry',seed]
        for name in modes:
            b = traces[name,seed]
            if name!='shared':
                assert a==b
            else:
                assert all(a[k]==b[k] for k in ('prefix','warm','idle','cue','x'))
                for x,y in zip(a['trace'],b['trace'],strict=True):
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                    if x['issued']!=y['issued']:
                        break
    earlier = report.earlier
    with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
        stats = earlier.study.panel.summarize(groups,waits,traces)
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['second'] = [r['seed'] for r in rows if r['active'][1:2]==[True]]
        s['pairs'] = [r['seed'] for r in rows if r['active'][1:3]==[True,True]]
        s['effects'] = []
        for r in rows:
            z = traces[name,r['seed']]
            lesson = z['material_lesson']
            s['effects'].append(dict(seed=r['seed'],g=r['group'],j=r['offer'],prior=z['material_prior'],
                                     measured=lesson and lesson['value'],
                                     slow=z['level']+run.adjustment(r['group'],r['offer'])))
        print(name,s['all'],s['sustained'],flush=True)
    contrasts = {k:earlier.study.prior.audit.matched.contrast('carry',k,groups,traces,waits)
                 for k in modes if k!='carry'}
    d = dict(groups=groups,statistics=stats,contrasts=contrasts,waits=waits,cpu=cpu+process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        summarize([k for k in run.MODES if (ROOT/k).exists()])
