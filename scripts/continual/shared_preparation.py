"""CL377. Native feasibility of a common preparation with an informed response."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import response_window as plan
from .response_window import phase,old,paths,digest,_write

ROOT = Path('artifacts/cl377_shared_preparation')
ROLES = ('original','normal','shared')


def common(rows,curve,limits):
    def bounds(r):
        return plan.box(r['ref'],r['first']-r['start'],r['goals'][5],round(r['at'])-5-r['first'],limits)
    lower,upper = map(np.stack,zip(*(bounds(rows[j]) for j in curve['compatible'])))
    lo,hi = lower.max(0),upper.min(0)
    assert np.all(lo<=hi+1.e-9)
    target = (lo+hi)/2.
    def slack(r):
        travel = .8*limits[0]
        width = (r['first']-r['start'])*travel
        q = np.clip(target,r['ref']-width,r['ref']+width)
        return round(r['at'])-5-r['first']-np.max(abs(q-r['goals'][5])/travel)
    selected = [r for r in rows if r['rescue']]+sorted(
                     [r for r in rows if not r['rescue']],key=slack)[:6]
    return target,sorted(selected,key=lambda r:r['first'],reverse=True)


def cases(files):
    limits = old.study.game.motor.Motor(False).limits[:,:5]
    rows = list(plan.examples(files,limits))
    curve = paths.load(files,plan.ROOT/'results.json')['panels'][0]['curve'][0]
    assert (curve['saved'],curve['lost'])==(5,0)
    target,selected = common(rows,curve,limits)
    logs,teachers = {},{}
    for i,role in enumerate(('center','frozen')):
        games = paths.load(files,old.audit.job.game.ROOT/role/f'live-{i}.json.gz')['games']
        for g in games:
            p, = g['points']
            logs[role,p['card']['id']] = p
    for i in range(4):
        for r in paths.load(files,phase.ROOT/f'case-{i}.json.gz')['rows']:
            teachers[r['player'],r['launch'],r['leg']] = r['trials']['both']
    for case in selected:
        key = tuple(case['key'])
        player,launch,j = key
        p = logs[player,launch]
        start = case['start']
        f = dict(q=[0.]*5,v=[0.]*5,speed=1.,need=0.,clock=case['at']-case['cue'])
        reference = np.stack([o[3] for o in p['obs']])
        if case['rescue']:
            ref = case['ref']
            seq = [ref]
            for cmd in teachers[key]['actions']:
                ref = np.clip(ref+limits[0]*cmd[:5],*limits[1:])
                seq.append(ref)
            reference = np.vstack((reference[:start],seq))
        np.testing.assert_allclose(reference[round(case['at'])-5],case['goals'][5],atol=1.e-10)
        yield dict(player=player,launch=launch,leg=j,cue=case['cue'],fits=dict(free=f),
                   legal=not case['rescue'],contact=bool(old.event(p['events'],'contact',1,j)),
                   first=case['first'],target=target,reference=reference),p,start


def branch(a,w,guard,limits,p,r,early,role):
    if role=='original':
        return phase.replay(a,w,guard,limits,p,r,early,role)
    at = round(r['fits']['free']['clock']+r['cue'])
    stride,lo,hi = limits
    def run(dz):
        exchange = a.exchange
        tick = 0
        def step(*args):
            nonlocal tick
            if tick==at-6 and dz:
                assert old.event(a.events,'legal_return',-1,r['leg'])
                a.data.qpos[a._ball_joint+2] += dz
            tick += 1
            return exchange(*args)
        notes = {}
        def command(q,v,remaining,ref,bounds):
            t = tick
            path = r['reference']
            if t==r['first']:
                notes['decision'] = ref.tolist()
            if t==at-5:
                notes['gap'] = (ref-path[t]).tolist()
            if t<r['first']:
                if role=='normal':
                    cmd = np.array(p['actions'][t][:5])
                    return cmd,np.clip(ref+stride*cmd,lo,hi)
                goal = r['target']
            else:
                goal = path[min(len(path)-1,max(at-5,t+1))]
            cmd = np.clip((goal-ref)/stride,-.8,.8)
            return cmd,np.clip(ref+stride*cmd,lo,hi)
        with patch.object(a,'exchange',step),patch.object(old,'command',command):
            u = phase.replay(a,w,guard,limits,p,r,early,'early')
        for v in u['track']:
            v.pop('error')  # Placeholder pose unused in this diagnostic.
        return dict(**u,**notes)
    base = run(0.)
    stress = [run(dz) for dz in (-.001,.001)] if not r['legal'] and phase.clean(base) else []
    return dict(**base,stress=stress,target=r['target'].tolist(),first=r['first'])


def run(index):
    def save(path,d):
        for f in map(Path,[__file__,plan.__file__,phase.__file__]):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(old,ROOT=ROOT,ROLES=ROLES,cases=cases,branch=branch,_write=save):
        old.run(index)


if __name__=='__main__':
    run(int(sys.argv[1]))
