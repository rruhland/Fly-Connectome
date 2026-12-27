"""CL1736. Recover rates, memory and all calibrated contacts from the record."""
import json
from pathlib import Path
import sys

import numpy as np

from . import coupled_timing as sim, adaptive_level_score as study
from .coupled_timing import ROOT, MODES, setup, train, observe
from .adaptive_level_score import check, arc, src, read
from .ready_position_trial_score import G, STEP, run, job, past


def response(row):
    # Independent expression of the center of mass of the impulse response.
    prior, cov = observe.acquire.learned()
    p = row['prefix']['prep']
    u = np.asarray([a['issued'][1:4] for a in [row['idle'][-1], *p[:-1]]])/STEP
    q = np.asarray([a['encoder'][1:4] for a in p])/STEP
    new = observe.condition(u, q, prior, cov)

    def time(v):
        return (sum(i*x for i, x in enumerate(v))+.625)/max(.5, .25+sum(v))
    return float(np.clip(np.mean([time(x)-time(y) for x, y in zip(new, prior)]), -1., 1.))


def ratio_weight(h, band, s, fit):
    early, late = fit['centers']
    knots = early if not band else late
    drop = len(early)+(band-1)*len(late) if band else 0
    w = np.array(fit['weights'])[int(s > 0), drop:drop+len(knots)]
    return np.tanh(abs(s)*train.fit.prior.basis([h], knots)[0]@w)


def verify(rows):
    """The original readout is logged before the two interpolations."""
    model = json.loads(sim.FIT.read_bytes())
    base = train.model()
    fit = past.values.model([])
    session = job.law.Session('instant')
    decisions = changes = 0
    responses = []
    for row in rows:
        s = response(row)
        responses.append(s)
        session.begin()
        o = np.array(row['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        revision = None
        for t, age in zip(row['trace'], run.ages(row), strict=True):
            now = np.array(t['issued'][1:4])/STEP-o
            if t['started']:
                body = session.read(np.array(t['encoder']))
            c, m, a = t['choice'], t.get('rateReadout'), t.get('recourse')
            assert bool(a) == bool(c) == bool(m) == (t['started'] and not t['stopped']
                                                      and t['opening'] is not None)
            if c:
                b, e = t['opening'], t['effect']
                if revision is None and e['n'] == 1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'], e['ratio']
                speed = b['rise']/b['ratio']
                time, ratio = revision or (b['time']+2*speed*(.55-b['ratio'])/G, .55)
                h = (time-t['obs']['now']-.5)*30
                limit = 4 if revision and h <= 0 else 7
                assert m['limit'] == limit == (7 if c['period'] is None else 4)
                band = 1+int(ratio > .71) if revision else 0
                alpha = ratio_weight(h, band, s, model)
                np.testing.assert_allclose(t['clockEvidence'], [s, alpha], atol=1e-8, rtol=0)
                j = 95 if ratio > .71 else 0
                assert (a['a'], a['b']) == (20, j if revision else None)
                weights, times = ((fit['late'][j], train.fit.prior.LATE) if revision
                                  else (fit['early'][20], train.fit.prior.EARLY))
                horizons = [h, h+np.sign(alpha)*model['shift']]
                blend = np.array([1-abs(alpha), abs(alpha)])
                raw = [run.fit.input_vector(hh, speed, body, ratio, o, ratio != .55)@base
                       for hh in horizons]
                extra = blend@train.fit.prior.basis(horizons, times)@weights
                np.testing.assert_allclose([*raw[0], h, speed, ratio, *body, extra],
                    [*m['raw'], m['h'], m['speed'], m['ratio'], *m['body'], a['extra']], atol=1e-8, rtol=0)
                delta = np.clip(np.floor(blend@raw+extra+.32*v-.10*u+.5),
                                np.maximum(-8, v-limit), np.minimum(8, v+limit))
                np.testing.assert_array_equal(delta, a['d'])
                np.testing.assert_array_equal(t['braking']['raw'], (u+delta)*STEP)
                delta = job.law.safe(delta, u, o)
                assert abs(t['visionBound']['age']-age) < 1e-8
                np.testing.assert_array_equal(t['visionBound']['raw'], (u+delta)*STEP)
                if age > .120-1/30:
                    changes += int(abs(delta).max() > 4)
                    delta = np.clip(delta, -4, 4)
                np.testing.assert_array_equal(u+delta, now)
                assert abs(delta-v).max() <= limit
                decisions += 1
            elif t['started'] and not t['stopped']:
                assert t['opening'] is None and abs(now-u).max() <= 4 and abs(now+o).max() <= 34
            else:
                np.testing.assert_array_equal(now, u)
            if t['started']:
                session.accept((now-u)*STEP)
            v, u = now-u, now
    return dict(decisions=decisions, changes=changes, encoder_updates=session.profile.updates,
                evidence=responses)


def block(g):
    timing = check.roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files = [Path(m.__file__) for m in (sim, study, check, check.check, check.old, check.audit,
                                       check.repeat, check.stop, check.baseline, job.law, arc)]
    files.extend([timing, Path(__file__), Path(check.count.__code__.co_filename)])
    cost = 0.
    proof, batch, ends = {}, {}, {}
    with setup.config():
        for mode in MODES:
            run = setup if mode in ('prior', 'adapt') else sim
            f, p = run.ROOT/f'cost-{mode}-{g}.json', run.path(g, mode)
            files.extend((f, p))
            rec = json.loads(f.read_bytes())
            if run is sim:
                cost += rec['cpu']
            rows = batch[mode] = read(p)
            proof[mode] = verify(rows) if run is sim else study.verify(rows)
            proof[mode]['preparation'] = study.audit(rows, 'adapt' if mode in ('adapt', 'both') else 'prior')
            stats, ends[mode] = check.certify(g, mode, rows, rec, clock, run)
            proof[mode].update(stats)
        checks = check.compare(g, batch, ends)
        for j, item in enumerate(checks):
            for k, rows in batch.items():
                item[k]['calibration'] = study.metrics(rows[j])
            if j == 0:
                for a, b in (('prior', 'adapt'), ('clock', 'both')):
                    assert batch[a][j]['trace'] == batch[b][j]['trace']
                    assert batch[a][j]['contacts'] == batch[b][j]['contacts']
    print('verified', g, proof, flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1])) if len(sys.argv) > 1 else study.finalize(sim)
