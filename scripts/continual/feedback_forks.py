"""CL544. Call joint feedback policies from the native practice environment."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import servo_flow as flow, achieved_games as inverse, rolling_cuts as cuts, local_effects as engine
from .rolling_cuts import worker, digest

ROOT = Path('artifacts/cl544_feedback_forks')
ROLES = ('rolling','contract','open','episode','inverse')
P = ct.POINTER(ct.c_double)
CONTROL = ct.CFUNCTYPE(None, ct.c_int, ct.c_int, P, P, P)
H = flow.H


def inject(code):
    code = code.split('extern "C" void trial_strokes_v4(')[0]
    code = code.replace("#pragma omp parallel num_threads(2)", "#pragma omp parallel num_threads(1)")
    markers = [
        ('double* approaches) {',
         'double* approaches, void (*policy)(int,int,const double*,const double*,double*)) {'),
        ('double obs[15];', 'double obs[15], proposed[5] = {};'),
        ('double u = goals[(static_cast<size_t>(i)*frames+t)*6+j] - y;',
         'if (j == 0) policy(i,t,obs,reference,proposed); double u = proposed[j];')]
    for old, new in markers:
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)
    return code


@lru_cache(maxsize=1)
def compiled():
    from scripts.experimental import tt1432_long_cut as long
    old = long.C.B.inject
    with patch.object(long, 'LENGTH', H), patch.object(long.C.B, 'inject', lambda s:inject(old(s))):
        fn = long.compiled.__wrapped__(False)
    fn.argtypes = [*fn.argtypes, CONTROL]
    return fn


def evaluate(long, sim, arena, cut, policies):
    cut.restore(arena)
    n = len(policies)
    qlog = np.zeros((n,H,5))
    rates = np.zeros_like(qlog)
    steps = [0]*n
    failed = []
    @CONTROL
    def step(i, t, q, ref, out):
        try:
            assert t == steps[i]
            steps[i] += 1
            qlog[i,t] = q[:5]
            u = policies[i](t, qlog[i,t].copy(), np.array(ref[:5]))
            if np.shape(u) != (5,) or not np.all(np.abs(u) <= .8):
                raise ValueError(u)
            rates[i,t] = u
            for j in range(5):
                out[j] = u[j]
        except BaseException as exc:
            failed.append(exc)
    fn = compiled()
    def native(*args):
        fn(*args, step)
    with patch.multiple(long.C, N=H, compiled=lambda:native):
        result = long.P.E.measure(sim, cut.args, np.zeros_like(rates))
    if failed:
        raise failed[0]
    assert min(steps) > 0
    np.testing.assert_array_equal(result['rates'], rates)
    # Reissue exactly what the controllers sent with the independent tape engine.
    advance = engine.native.advance
    with patch.object(advance,'LEAD',H-32):
        proof, _ = advance.extended(arena, sim, cut, False, rates)
    for key in ('legal','approach','landing','exit'):
        np.testing.assert_array_equal(result[key], proof[key])
    return result, rates, qlog, steps


class Bank:
    def __init__(self, arm, files):
        self.train = worker.training(files)
        bank = engine.motor.Motor(False)
        self.stride = bank.limits[0,:5]
        self.records = flow.practice(bank.observer)
        self.old = flow.archive.history(bank.observer)
        self.model, self.ids, _ = inverse.train(files)
        self.arm = arm
        files.update((*flow.SOURCES,flow.prior.ALLOCATION,engine.motor.BANK,
                      inverse.fast.ensemble.job.forecast.optics.gap.DATA))

    def policies(self, key, h, tape):
        a, b = (flow.Flow(self.records,key,self.stride,blind) for blind in (False,True))
        c = flow.archive.Readout(self.old,key)
        p = inverse.Player(self.arm,'frozen',self.model)
        p.cue(h, int(key[-1]))
        return [lambda j,q,r:tape[j],lambda j,q,r:a.step(j,flow.state(None,q,r)),
                lambda j,q,r:b.step(j,None),lambda j,q,r:c.step(j,q),
                lambda j,q,r:p.command(None,q,r)]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body, tt2160_deep_contact as view
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (cuts,worker,cuts.revise,cuts.live,engine,engine.access,
        engine.access.stand,engine.motor,engine.motor.cam,engine.motor.path,engine.native,
        engine.native.advance,engine.native.advance.a,engine.half_table,flow,flow.archive,flow.prior,
        inverse,inverse.skill,inverse.fast,inverse.fast.ensemble,inverse.fast.policy,
        body,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E,view))
    bank = Bank(body.Arm(),files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                assert not s['received'] and not s['latch'] and p['card']['id'] not in bank.ids
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                key = np.r_[r['choice']['f'],r['choice']['key']]
                tape = cuts.command(bank.train,p,tick,r)
                def actors():
                    return bank.policies(key,h,tape)
                result,u,q,steps = evaluate(long,sim,arena,cut,actors())
                n = min(steps[0],len(p['obs'])-tick,r.get('recovery',tick+H)-tick)
                np.testing.assert_allclose(q[0,:n],np.array([v[2] for v in p['obs'][tick:tick+n]]),
                                           atol=1.e-10,rtol=0.)
                side = engine.half_table.outcome(result['legal'],result['landing'])
                hit = result['approach'][:,18] == 1
                engine.check(p,j,dict(side=int(side[0]),hit=bool(hit[0])))
                awards = np.zeros((len(u),3),bool)
                awards[:,0] = result['legal']
                ids = np.flatnonzero(awards[:,0])
                if len(ids):
                    for k,dz in enumerate((-.001,.001),1):
                        changed = t.A.shifted(arena,cut,dz)
                        policies = actors()
                        alt,*_ = evaluate(long,sim,arena,changed,[policies[i] for i in ids])
                        awards[ids,k] = alt['legal']
                rows.append(dict(game=int(s['index'][0]),id=p['card']['id'],leg=j,steps=steps,
                    key=key.tolist(),checked=n,awards=awards.tolist(),hit=hit.tolist(),
                    side=side.tolist(),u=u.tolist(),q=q.tolist()))
                print(slot,len(rows),side,flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__ == '__main__':
    run(int(sys.argv[1]))
