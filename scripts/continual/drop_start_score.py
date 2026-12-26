"""CL1253. Independently check priors and feedback and recover collision geometry."""
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import drop_start as run,clip_play_score as earlier_clip,changed_ball_score as prior
from .drop_start import ROLES,ROOT
from .body_cross_score import original,linear,paired,sim,earlier,blend,count

audit = prior.audit
blade = prior.quiet.audit.blade


def seed(g,k):
    if k=='online':
        return run.clip_play.clip_transfer.PRIOR
    if k in ('static','balanced'):
        return float(np.mean(json.loads(run.BANK.read_text())['mu']))
    high = run.level(g,0)==max(run.LEVEL)
    return earlier_clip.source((2 if g>1 else 0)+int(high^(k=='wrong')))


def check(history,g,role):
    name = history[0]['role']
    with patch.object(prior.old,'restore',lambda *_:seed(g,name)):
        return audit(history,g,'shared' if name=='static' else 'recall')


def geometry(world):
    def sample(t,point=None):
        f = world.sample(t)
        center = world.rig.face(f)
        ball = f.ball if point is None else point
        delta = ball-center
        x,y,z = f.rotation.T@delta
        return dict(t=t,center=center.tolist(),ball=ball.tolist(),normal=f.rotation[:,2].tolist(),
                    x=float(x),y=float(y),z=float(z),radius=float(np.hypot(x,y)))
    landings = []
    for h in world.hits:
        a = sample(h['time'])
        assert abs(a['radius']-h['radius'])<1.e-8 and abs(a['z']-.026)<1.e-7
        landings.append(a)
    edge = None
    if world.end=='edge':
        t = next(t for t,f in zip(world.times,world.frames,strict=True) if t>=0 and f.ball is None)
        edge = sample(t,world.ball)
        assert edge['radius']>.076 and edge['z']<=.026
    return dict(blade(world),landings=landings,edge=edge)


def verify(g):
    start = process_time()
    with (patch.multiple(original,run=run,ROLES=ROLES),patch.object(prior,'audit',check),
          patch.object(prior.quiet.audit,'blade',geometry),
          patch.multiple(linear,linearize=paired.combined,verify=paired.check)):
        result = original.verify(g)
    raw = sim.play.read(run.path(g))
    ref = raw[:9]
    for k in ROLES:
        rows = [r for r in raw if r['role']==k]
        check(rows,g,'shared')
        blend.check([dict(r,role='fresh') for r in rows])
        assert not any(t['started'] for t in rows[-1]['trace'])
        if k=='static':
            assert rows[0]['trace']==ref[0]['trace']
        changed = False
        for j,(a,b) in enumerate(zip(rows,ref,strict=True)):
            assert a['seed']==125301+g*9+j and a['level']==run.level(g,j)
            assert all(a[f]==b[f] for f in ('seed','offer','level','angle','release_z','framing','warm'))
            if changed:
                continue
            assert a['prefix']==b['prefix']
            for t,u in zip(a['trace'],b['trace'],strict=True):
                assert t['obs']==u['obs'] and t['encoder']==u['encoder']
                if t['issued']!=u['issued']:
                    assert a['optical_prior']!=b['optical_prior']
                    changed = True
                    break
    return (*result[:-1],process_time()-start)


def first_rise(r):
    first = next((t for t in r['trace'] if t['effect']['ratio'] is not None),None)
    lead = None
    if first and len(r['contacts'])>=2:
        lead = 1000*(r['contacts'][1]['time']-first['obs']['now'])
    return dict(seed=r['seed'],offer=r['offer'],evidence=first is not None,lead=lead)


def finish():
    dest = ROOT/'results.json'
    d = json.loads(dest.read_text())
    phases = dict(first=[0],second=[1],changed=[2,3,4],back=[5,6,7])
    rows = [r for g in range(4) for r in sim.play.read(run.path(g)) if r['offer']<8]
    for k,s in d['statistics'].items():
        s['release'] = {tag:count([r for r in d['groups'][k] if r['offer'] in ids]) for tag,ids in phases.items()}
        s['rise'] = [first_rise(r) for r in rows if r['role']==k]
        for row in d['groups'][k]:
            b = row['recovery']['blade']
            assert len(b['landings'])==len(row['active']) and bool(b['edge'])==(row['end']=='edge')
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    src = run.clip_play.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(earlier_clip.__file__),ROOT/'PROTOCOL.md',src,run.BANK,
             *map(Path,json.loads(src.read_text())['pins']),*[run.path(g) for g in range(4)]}
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,{},'blend')
    finish()


if __name__=='__main__':
    main()
