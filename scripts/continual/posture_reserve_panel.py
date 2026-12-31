"""CL1940. Evaluate both signs on every history before drawing conclusions."""
from pathlib import Path
import sys
from time import thread_time_ns
import numpy as np

from . import posture_reserve_prior as prior
from .posture_reserve_prior import ROOT, policy, cpu, digest, pins, study, native

PLAN = ROOT/'EVALUATE.md'
LOCK = '258bc7edf49e5bff09d1cf6037ccfdce36cea7f1ee5fb16f644d3e3582ca56c9'
OUT = ROOT/'panel.json.gz'


class Direction:
    def __init__(self, games):
        x, y, ready = [], [], []
        for g in games:
            obs = g['points'][0]['obs']
            for j, req in enumerate(g['requests'][1:]):
                t = g['requests'][j]['recovery']+4
                x.append(self.packet(obs[t][1]))
                y.append(np.sign(req['choice']['f'][0]))
                ready.append(obs[req['tick']][3])
        self.scale, self.x, self.y = np.std(x, axis=0), np.asarray(x), np.asarray(y)
        self.ready = np.array(ready[0])
        assert np.all(self.ready == ready)

    @staticmethod
    def packet(x):
        return [0., -1., 1.5, 0., 3., .5] if x is None else x

    def predict(self, x):
        d = (self.x-self.packet(x))/self.scale
        weight = np.exp(-.25*np.sum(d*d, axis=1))
        return float(weight@self.y/weight.sum())


def plan(learner, side_model, limits, meta, bias, elbow=True):
    t0 = thread_time_ns()
    ref = np.asarray(meta['initial'])
    ready = side_model.ready
    prep, q, first, side = prior.move(ref, ready, limits, bias, meta['credit']-meta['start'], meta['packets'])
    if not elbow:
        prep[:, 2] = np.r_[np.asarray(meta['origin'])[:, 2], np.zeros(len(meta['packets']))]
        q[2] = ready[2]
    f = np.asarray(meta['f'])
    use = bool(policy.low(f) and f[2] < .49 and f[0]*bias >= 0.)
    if use:
        u = policy.approach(learner.code(f), q, limits)
    else:
        u = policy.rejoin(np.asarray(meta['base']), q-ready, f, limits)
    us = (thread_time_ns()-t0)/1000.
    return np.vstack((prep, u)), use, us


def plans(learner, side_model, limits, meta):
    t0 = thread_time_ns()
    guess = side_model.predict(meta['outgoing'])
    side_us = (thread_time_ns()-t0)/1000.
    sign = 1 if guess >= 0 else -1
    assert np.array_equal(side_model.ready, meta['ref'])
    labels = {}
    use = {}
    f = np.asarray(meta['f'])
    active = bool(policy.low(f) and f[2] < .49)
    old, _ = native.actions(learner, limits, meta, (1.,))
    labels['base'] = np.vstack(old['base'])
    labels['late'] = np.vstack(old['late'] if active else old['base'])
    labels['receipt'] = np.vstack(old['1.0'] if active else old['merge'])
    for name, bias in (('plus', .55), ('minus', -.55), ('neutral', 0.)):
        labels[name], use[name], elapsed = plan(learner, side_model, limits, meta, bias)
        if name == 'neutral':
            continue
        if bias*sign > 0:
            elapsed_us = elapsed+side_us
            labels['learned'] = labels[name]
            use['learned'] = use[name]
            labels['no_elbow'] = plan(learner, side_model, limits, meta, bias, False)[0]
        else:
            labels['reverse'] = labels[name]
        merge = labels[name]
        if use[name]:
            proposal, _ = prior.propose(learner, limits, meta, bias, ())
            merge = proposal['merge']
        labels['merge_'+name] = merge
        if bias*sign > 0:
            labels['merge'] = merge
    assert all(len(u) == meta['cue']-meta['start']+46 and abs(u).max() <= .8 for u in labels.values())
    return labels, dict(active=active, guess=guess, use=use, us=elapsed_us)


def run():
    from . import interior_contact_native as engine
    from . import recovery_clock, body_start
    assert digest(PLAN) == LOCK and not OUT.exists()
    files = {PLAN, native.PILOT, prior.EXTRA, *map(lambda m: Path(m.__file__),
             (engine, native, prior, recovery_clock, body_start)), Path(__file__)}
    learner = native.model(files)
    games = native.read(native.phase.TRAIN)['games']
    side_model = Direction(games)
    excluded = {g['points'][0]['card']['id'] for g in games}
    rows = []
    with engine.court(files) as (limits, deliver, _, checks):
        for meta, source, s, row, p in native.cases(914, files):
            assert meta['uid'] not in excluded
            start = meta['start']
            meta.update(initial=p['obs'][start][3], outgoing=p['obs'][start][1])
            labels, details = plans(learner, side_model, limits, meta)
            lead = meta['cue']-start
            trials, index, saved = [], {}, {}
            for name, tape in labels.items():
                key = tape.tobytes()
                if key not in saved:
                    saved[key] = len(trials)
                    rec = deliver(source, s, tape, lead)
                    trials.append(rec)
                index[name] = saved[key]
            base = trials[0]
            assert not base['reason']
            np.testing.assert_allclose(base['history'], [x[2] for x in p['obs'][start:meta['cue']+1]],
                                       atol=1.e-7, rtol=0.)
            assert [g['win'] for g in base['grades']] == [h[0] for h in row['wins']]
            assert [g['hit'] for g in base['grades']] == [h[0] for h in row['hits']]
            rows.append(dict(meta=meta, details=details, index=index, trials=trials))
            if len(rows)%10 == 0 or details['active']:
                print(len(rows), len(checks), round(cpu(), 2), flush=True)
        study.save(OUT, dict(rows=rows, limits=limits.tolist(), checks=len(checks), cpu=cpu(), pins=pins(files)))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()
