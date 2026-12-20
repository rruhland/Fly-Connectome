"""CL653. Replace only the arm memory and test both recorded continuations."""
from copy import deepcopy
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import available_cue as guard,fresh_motion_score as audit
from .available_cue import job
from .fresh_motion_score import _read,live,digest

ROOT = Path('artifacts/cl653_memory_fork')
ROLES = ('twice','carry')


def reissue(agent,g,i):
    n = 0
    agent.begin((-1,1)[i%2])
    for k,p in enumerate(g['points']):
        agent.point()
        for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
            cmd = agent.step(receipt,x,np.array(q),np.array(r))
            if not np.array_equal(cmd,u[:5]):
                return dict(identical=False,matched=n,point=k,tick=j,
                            max_difference=float(np.max(np.abs(np.subtract(cmd,u[:5])))))
            n += 1
    assert agent.player.memory.n==g['history']
    return dict(identical=True,matched=n,score=g['returns'])


def exchange(agent,donor):
    probe = deepcopy(agent)
    probe.player.model.prior = deepcopy(donor.player.model.prior)
    probe.player.memory.n = donor.player.memory.n
    return probe


def first(g,h):
    for k,(a,b) in enumerate(zip(g['points'],h['points'])):
        assert a['card']==b['card'] and a['shot']==b['shot']
        for j,(u,v) in enumerate(zip(a['actions'],b['actions'])):
            if u!=v:
                assert a['obs'][:j+1]==b['obs'][:j+1]
                t = sum(len(p['obs']) for p in g['points'][:k])+j
                leg = max(i for i,r in enumerate(g['requests']) if r['tick']<=t)
                r = g['requests'][leg]
                return dict(point=k,tick=j,leg=leg,age=t-r['tick'],won=leg<g['returns'],
                            changes=r['optics']['changes'],magnitude=float(np.max(np.abs(np.subtract(u,v)))))
        assert len(a['actions'])==len(b['actions'])
    assert len(g['points'])==len(h['points'])


def run():
    start = process_time()
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(guard.__file__),Path(audit.__file__),ROOT/'PROTOCOL.md',
             Path(guard.cue.__file__),Path(guard.cam.__file__),Path(live.__file__)}
    streams,agents = [],[]
    training = live.base.fit.load(files)
    for role in ROLES:
        stream,_ = audit.audit.verify(job.ROOT,role,job.ROLES.index(role),files)
        streams.append(stream)
        a = job.build(role,training,files)
        a.player.memory.read = lambda key:np.zeros((46,5))
        agents.append(a)
    rows = []
    for i,(g,h) in enumerate(zip(*streams,strict=True)):
        delta = first(g,h)
        a,b = agents
        def coef(agent):
            _,gram,rhs = agent.player.model.prior
            return live.solve(gram,rhs)
        difference = float(np.max(np.abs(coef(a)-coef(b))))
        if delta is not None or rows:
            reverse = reissue(exchange(a,b),h,i)
            forward = reissue(exchange(b,a),g,i)
            rows.append(dict(start=i,scores=[g['returns'],h['returns']],first=delta,
                             max_change=difference,carry_body=reverse,twice_body=forward))
            print(i,delta['leg'] if delta else None,difference,reverse,forward)
        for agent,game in zip(agents,(g,h),strict=True):
            assert reissue(agent,game,i)['identical']
            assert agent.requests==game['requests']
        if g['returns']!=h['returns']:
            assert i==10
            break
    last = rows[-1]
    explained = last['carry_body']['identical'] and last['twice_body']['identical']
    audit.audit.save(ROOT,files,start,0.,rows=rows,explained=explained)


if __name__=='__main__':
    with patch.object(guard.cue,'eligible',guard.available),patch.object(live,'N',job.N):
        run()
