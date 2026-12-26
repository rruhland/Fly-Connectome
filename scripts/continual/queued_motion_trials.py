"""CL1475. Score late writes on CL510 native development cuts, with independent reissue."""
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
import sys
from time import process_time

import numpy as np

from . import queued_motion as motor

ROOT = Path('artifacts/cl1475_queued_motion')
SOURCE = ROOT.parent/'cl651_fresh_motion/carry/live-3.json.gz'
ROLES = {
    2: ('native', 'fifo', 'clock', 'catch', 'online', 'frozen', 'rotated', 'generic', 'stale'),
    3: ('fifo', 'clock', 'catch', 'online', 'generic'),
}


def cpu():
    children = getrusage(RUSAGE_CHILDREN)
    return process_time()+children.ru_utime+children.ru_stime


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_pins():
    plan = ROOT/'PROTOCOL.md'
    files = {plan, Path(__file__), Path(motor.__file__)}
    for line in plan.read_text().split('```')[1].splitlines():
        if line:
            expected, path = line.split()
            if expected != digest(path):
                raise ValueError(path)
            files.add(Path(path))
    return files


def donor(stride, held):
    model = motor.Response()
    for game in json.loads(gzip.decompress(SOURCE.read_bytes()))['games']:
        assert game['complete']
        for point in game['points']:
            assert point['card']['id'] not in held
            q, ref = np.array([o[2:] for o in point['obs']]).transpose(1, 0, 2)
            model.fit(q, ref, stride)
    return model


class Policy:
    """A real FIFO around a policy. The returned command is the newly applied one."""

    def __init__(self, role, delay, model, limits, clock, start, rates):
        self.role = role
        self.delay = 0 if role == 'native' else delay
        self.limits = limits
        self.rates = rates
        self.desired = motor.references(start, np.pad(rates, ((0, delay), (0, 0))), limits)
        self.pending = [(np.zeros(5), start.copy()) for _ in range(self.delay)]
        self.expected = start
        self.feedback = None if model is None else motor.Feedback(
            model, limits, clock, update=role != 'frozen', use_queue=role != 'stale')
        self.forecasts = []
        self.issued = []

    def __call__(self, t, q, ref):
        if np.max(abs(ref-self.expected)) > 1.e-10:
            raise ValueError('Mismatched reference receipt')
        queued = [target for _, target in self.pending]
        last = queued[-1] if queued else ref
        stride, lo, hi = self.limits
        if self.feedback is not None:
            rate, forecast = self.feedback.issue(t, q, ref, queued, self.desired)
            self.forecasts.append(forecast)
        elif self.role == 'catch':
            rate = motor.target_rate(self.desired[t+self.delay+1], last, stride)
        else:
            rate = self.rates[t]
        self.issued.append(rate)
        self.pending.append((rate, np.clip(last+stride*rate, lo, hi)))
        out, self.expected = self.pending.pop(0)
        return out


def movement(delta):
    turns = (delta[1:]*delta[:-1] < 0) & (np.minimum(abs(delta[1:]), abs(delta[:-1])) > .001)
    speed2 = (delta**2).sum()
    return dict(travel=float(abs(delta).sum()), turns=int(turns.sum()),
                jerk_speed=float(np.sqrt((np.diff(delta, n=2, axis=0)**2).sum()/speed2)*3600)
                if speed2 else 0.)


def observed(policy, result, applied, measured, i, n, common):
    delay = policy.delay
    issued = np.array(policy.issued)
    assert n == len(issued)
    np.testing.assert_array_equal(applied[:n], np.pad(issued, ((delay, 0), (0, 0)))[:n])
    row = dict(legal=bool(result['legal'][i]), contact=bool(result['approach'][i, 18] == 1),
               steps=n, sent=sha256(issued.tobytes()).hexdigest(),
               issued=movement(issued[:common-1]*policy.limits[0]),
               measured=movement(np.diff(measured[:common], axis=0)))
    if policy.forecasts and n > delay:
        old = measured[:n-delay]
        actual = measured[delay:n]
        predicted = np.array(policy.forecasts)[:n-delay]
        linear = old+delay*np.diff(old, axis=0, prepend=old[:1])
        row['pending_mae'] = {name:float(abs(actual-x).mean())
                              for name,x in dict(model=predicted, hold=old, linear=linear).items()}
    return row


def report(rows, roles):
    summary = {}
    for role in roles:
        trials = [r['arms'][role] for r in rows]
        wins = [v['legal'] for v in trials]
        entry = dict(legal=sum(wins), contacts=sum(v['contact'] for v in trials),
                     first=sum(w and r['leg']==0 for w,r in zip(wins,rows,strict=True)),
                     early=sum(w and r['game']<6 for w,r in zip(wins,rows,strict=True)))
        for k in ('issued','measured','pending_mae'):
            samples = [r[k] for r in trials if k in r]
            if samples:
                entry[k] = {key:float(np.mean([v[key] for v in samples])) for key in samples[0]}
        entry['against'] = {}
        for other in roles:
            if role == other:
                continue
            totals, saved, lost = {}, [], []
            for r, win in zip(rows, wins, strict=True):
                d = int(win)-int(r['arms'][other]['legal'])
                totals[r['game']] = totals.get(r['game'], 0)+d
                if d:
                    (saved if d>0 else lost).append([r['id'],r['leg']])
            entry['against'][other] = dict(saved=saved, lost=lost, net=sum(totals.values()),
                trimmed=sum(totals.values())-max(0,max(totals.values())))
        summary[role] = entry
    return summary


def main():
    sys.setrecursionlimit(6000)
    files = check_pins()
    from . import intercept_memory_trials as study, feedback_forks as forks
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    engine, cuts = study.engine, study.cuts
    files.add(long.C.L.F.CPP)
    files.update(Path(m.__file__) for m in (study, forks, study.memory, study.motion_attention,
        cuts, cuts.recorder, cuts.live, cuts.revise, engine, engine.access, engine.access.stand,
        engine.native, engine.native.advance, engine.native.advance.a, t, t.A, long, long.C, long.C.B,
        long.C.L.F, long.P.cache, long.P.E))
    bank, excluded, _ = study.training(files)
    cases = []
    for slot in range(4):
        source = study.ROOT/f'case-{slot}.json.gz'
        previous = json.loads(gzip.decompress(source.read_bytes()))
        assert all(digest(k)==v for k,v in previous['pins'].items())
        for case, row in zip(cuts.cases(slot,files),previous['rows'],strict=True):
            state, point, _, leg, request, public = case
            assert (point['card']['id'],leg)==(row['id'],row['leg'])
            assert row['id'] not in excluded and not state['received'] and not state['latch']
            cases.append((row,state,request,public))
    cases.sort(key=lambda z:(z[0]['game'], z[0]['leg']))
    assert len(cases)==93 and len(set(r['id'] for r, *_ in cases))==24
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{core})
    arena, hand, sim, stock, guard = engine.access.setup(t, core, np.zeros(3))
    try:
        limits = hand.limits[:, :5]
        history = donor(limits[0], {r['id'] for r,*_ in cases})
        memories = {d:{role:(motor.Response() if role=='generic' else history.prior(int(role=='rotated')))
                       for role in roles if role in ('online','frozen','rotated','generic','stale')}
                    for d,roles in ROLES.items()}
        rows = {d:[] for d in ROLES}
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for row, state, request, public in cases:
                if cpu() > 88:
                    break
                engine.access.relocate(arena,state,hand,long,np.zeros(3))
                assert not guard.violations(arena.data, update=False)
                args = (np.zeros_like(hand.actor.gain),state['q'],state['prev'],state['ref'],hand.limits[0])
                cut = long.P.cache._Cut(state['state'],False,args)
                ref = np.array(public['ref'][:5])
                f = np.array(request['choice']['f'])
                idx, w = study.memory.address(bank[0],f)
                code = w@bank[1][idx]
                clock = 60*f[2]
                rates = study.memory.decode(code,clock,ref,limits)
                assert study.stamp(rates)==row['integrated']['stamp']
                policies = {}
                for d, roles in ROLES.items():
                    if d==3 and row['leg']:
                        continue
                    faster = study.memory.decode(code,clock-d,ref,limits)
                    for role in roles:
                        policies[d,role] = Policy(role,d,memories[d].get(role),limits,clock,ref,
                                                  faster if role=='clock' else rates)
                with engine.native.source.surface(arena,sim,engine.LEVELS['regular']):
                    result, u, q, steps = forks.evaluate(long,sim,arena,cut,list(policies.values()))
                assert bool(result['legal'][0]) == row['integrated']['legal']
                assert bool(result['approach'][0,18]==1) == row['integrated']['contact']
                assert np.max(abs(q[:,0]-public['q'])) < 1.e-10
                common = min(steps)
                info = {}
                for i,((d,role),policy) in enumerate(policies.items()):
                    record = info.setdefault(d,dict(game=row['game'], id=row['id'], leg=row['leg'],
                                                    common=common, arms={}))
                    record['arms'][role] = observed(policy,result,u[i],q[i],i,steps[i],common)
                for d, record in info.items():
                    rows[d].append(record)
                if len(rows[2]) % 10 == 1:
                    print(len(rows[2]),round(cpu(),2),flush=True)
    finally:
        arena.close()
        stock.close()
    summary = {d:report(data, ROLES[d]) for d,data in rows.items() if data}
    for d, stats in summary.items():
        print(d,len(rows[d]),{role:s['legal'] for role,s in stats.items()})
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    doc = dict(summary=summary,rows=rows,donor_transitions=history.n, donor_weights=history.weights().tolist(),
               final_weights={d:{k:m.weights().tolist() for k,m in mem.items()} for d,mem in memories.items()},
               pins=pins,cpu=cpu())
    (ROOT/'results.json').write_text(json.dumps(doc,allow_nan=False,separators=(',',':'))+'\n')
    print('CPU including compiler',cpu(),flush=True)


if __name__=='__main__':
    main()
