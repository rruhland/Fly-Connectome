"""CL1064. Retain physical history while changing the body memory at a cue."""
from copy import deepcopy
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np

from . import history_states as states
from .history_states import ROOT,STREAMS,worker,live,prepared,digest
from .body_games import game,PITCH,source,GRID,Reader
from .body_crossover import trial,engine

ROLES = ('fixed','sample','carry','both','informed')


def readers(history,limits,sample):
    models = {}
    for n,k in enumerate(ROLES[:4]):
        m = models[k] = Reader(limits,history if n>=2 else history[:4])
        m.begin()
        if n%2:
            m.likelihood = sample.copy()
    return models


def update(m,q,sent):
    # Condition all estimates on what was actually sent in the shared prefix.
    z = source.base.encoder(q[PITCH])
    if m.last is not None:
        err = (z-m.last-np.clip(m.refs-m.last,-.045,.045))/.006
        m.likelihood /= 1.+err**2
        m.likelihood /= m.likelihood.max(axis=0)
    m.last = z
    prob = live.posterior(m.priors,m.likelihood)
    est = prob.T@GRID
    center = np.sum(prob*m.refs,axis=0)
    m.refs = np.clip(m.refs+m.stride*np.clip(GRID[:,None]*sent[PITCH],-.8,.8),m.lo,m.hi)
    return est,center


def histories(slot,files):
    data = states.load(slot,files)
    samples = prepared.sample.samples(files)
    files.update(Path(m.__file__) for m in (game,game.base,game.base.fit,game.job,prepared.sample,source.base,source.job))
    files.update(game.job.prior.WARM)
    skill = game.job.Rally('online',game.base.fit.load(files))
    skill.player.memory.read = lambda key:np.zeros((46,5))
    limits = skill.player.bank.limits[:,:5]
    history = live.lessons(files)
    result = {}
    actual = ROLES[slot]
    for i,(g,traces) in enumerate(zip(data['games'],data['traces'],strict=True)):
        skill.begin((-1,1)[i%2])
        drive = live.ORDER[i]
        strength = source.strength(drive)
        sample = samples[i]
        likelihood = prepared.sample.evidence(limits,sample['ref'],sample['u'],sample['q'][drive])
        models = readers(history,limits,likelihood)
        starts = {r['tick'] for r in g['requests']}
        tick = 0
        for j,(p,trace) in enumerate(zip(g['points'],traces,strict=True)):
            skill.point()
            desired = np.array(p['obs'][0][3])
            for m in models.values():
                m.start(desired)
            before,moves = {},[]
            for t,(obs,log,applied) in enumerate(zip(p['obs'],trace,p['actions'],strict=True)):
                receipt,x,q,ref = obs
                q = np.asarray(q)
                if tick in starts:
                    before[t] = deepcopy(models)
                intended = skill.step(receipt,x,q,desired)
                moves.append((desired,intended))
                sent = np.array(log[0])
                for k,m in models.items():
                    gain,center = update(m,q,sent)
                    if k==actual:
                        assert gain.tolist()==log[1] and center.tolist()==log[2]
                        u = intended.copy()
                        u[PITCH] = np.clip(((desired[PITCH]-center)/m.stride+u[PITCH])/gain,-.8,.8)
                        assert u.tolist()==log[0]
                assert np.clip(sent*strength,-.8,.8).tolist()==applied[:5]
                desired = np.clip(desired+limits[0]*intended,limits[1],limits[2])
                tick += 1
            for t,models_before in before.items():
                plan = moves[t:t+trial.H]
                while len(plan)<trial.H:
                    plan.append((desired,np.zeros(5)))
                result[i,j,t] = (plan,models_before)
        assert skill.requests==g['requests'] and g['history']==skill.player.memory.memory.n
        models[actual].store()
        history.append(models[actual].history[-1])
    return result


def controllers(plan,models,strength):
    def branch(reader):
        def act(t,q,unused):
            target,u = plan[t]
            sent,_,_ = reader.act(q,target,u)
            return np.clip(strength*sent,-.8,.8)
        return act
    def informed(t,q,ref):
        target,u = plan[t]
        cmd = u.copy()
        cmd[PITCH] = np.clip(((target[PITCH]-ref[PITCH])/models['fixed'].stride+u[PITCH])/strength[PITCH],-.8,.8)
        return np.clip(cmd*strength,-.8,.8)
    return [branch(models[k]) for k in ROLES[:4]]+[informed]


def run(slot):
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (trial,engine,engine.access,engine.native,engine.native.advance,
                 engine.native.advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    snapshots = histories(slot,files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for s,p,tick,j,r,h in states.cases(slot,files):
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                key = (r['game'],r['point'],tick)
                plan,models = snapshots.pop(key)
                actors = controllers(plan,models,source.strength(live.ORDER[r['game']]))
                out,u,q,steps = trial.evaluate(long,sim,arena,cut,actors)
                side = engine.half_table.outcome(out['legal'],out['landing'])
                hit = out['approach'][:,18]==1
                engine.check(p,j,dict(side=int(side[slot]),hit=bool(hit[slot])))
                n = min(steps[slot],len(p['actions'])-tick)
                np.testing.assert_allclose(u[slot,:n],[a[:5] for a in p['actions'][tick:tick+n]],rtol=0,atol=1.e-10)
                rows.append(dict(key=key,leg=j,steps=steps,side=side.tolist(),hit=hit.tolist(),
                                 u=u.tolist(),q=q.tolist(),intent=np.array(plan).tolist()))
    finally:
        arena.close()
        stock.close()
    assert not snapshots
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
