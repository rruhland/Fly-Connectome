"""CL1750. Independent initialization and public command reconstruction."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import table_observer as exp, ready_credit_parts as parts, adaptive_level_score as study
from .adaptive_level_score import check, read, src
from .plant_switch_score import sim, old, stop, gap, baseline, repeat, audit, roster
from .table_observer import ROOT, MODES


def initial(row):
    u, q = parts.main.ready(row)
    cold = exp.source.prior({}, 'cold')
    raw = np.stack([np.r_[cold['mean'], np.array(cold['P']).ravel()], exp.run.start(1)[0]])
    collection = exp.learned()
    states = parts.initialize(exp.train, u, q, raw, collection[1])
    bank = dict(prior=raw[1], cold=states[0], table=states[-1], frozen=states[-1])
    for k, v in bank.items():
        np.testing.assert_allclose(v, exp.state(row, k, raw[1], collection), rtol=0, atol=1.e-12)
    return bank


def verify(rows, mode, start):
    session = check.job.law.Session

    def make(_):
        actor = session('fixed' if mode == 'frozen' else 'instant')
        actor.profile.model.p[:] = start[24:].reshape(24, 24)
        return actor

    def replay(data, _):
        with (patch.object(check.job.law, 'Session', make),
              patch.object(sim.prev, 'estimate', lambda *_: start[:24]),
              patch.object(sim.prev, 'learned', lambda: None)):
            return check.check.verify(data, 'prior')

    with patch.object(check, 'verify', replay):
        return study.verify(rows)


def forecast(row, bank):
    trace = row['trace']
    k = next((i for i, t in enumerate(trace) if t['started'] and not t['stopped']), None)
    if k is None:
        return None
    end = min(k+5, len(trace)-1, next((i for i, t in enumerate(trace) if t['stopped']), len(trace)))
    assert 0 < k < end
    u = np.asarray([t['issued'][1:4] for t in trace[k-1:end]])/exp.run.STEP
    q = np.asarray([t['encoder'] for t in trace[k:end+1]])/exp.run.STEP
    errors = parts.main.errors(np.stack(list(bank.values()))[:, :24], np.diff(u, axis=0), q)
    return {name: v.tolist() for name, v in zip(bank, errors, strict=True)}


def block(index):
    g = index%4
    timing = roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts'][0]
    files = [Path(m.__file__) for m in (exp, parts, parts.main, check, study, study.practice,
             check.check, old, stop, baseline, repeat, audit, roster, check.job.law)]
    files.extend([Path(__file__), timing, Path(check.count.__code__.co_filename)])
    proof, batch, ends = {}, {}, {}
    cost = 0.
    with exp.config(index):
        for mode in MODES if index < 16 else ('table',):
            f, p = ROOT/f'cost-{mode}-{index}.json', exp.path(index, mode)
            files.extend((f, p))
            rec = json.loads(f.read_bytes())
            cost += rec['cpu']
            assert src.pins(list(map(Path, rec['pins']))) == rec['pins']
            assert rec['curves'] == exp.curves(index)
            rows = batch[mode] = read(p)
            r, = rows
            assert r['seed'] == 175001+9*index and r['offer'] == 0
            assert r['angle'] == exp.profile(index)[0]
            assert tuple(map(len, (r['warm'], r['idle'], r['prefix']['prep'], r['trace']))) == (1,10,60,75)
            bank = initial(r)
            proof[mode] = verify(rows, mode, bank[mode])
            with sim.config(), sim.active.config(), roster.config(), patch.object(baseline, 'OFFERS', [0]):
                frames, = rec['receipts']
                old.check_age(frames, clock, exp.profile(index)[3])
                stop.timing.verify(r, frames, gap.clock(g))
                proof[mode].update(removed=baseline.masks(rows, rec['log'], g))
            run = lambda group, m, receipts: exp.condition(index, m, receipts)
            proof[mode].update(reissued=repeat.replay(rows, g, mode, run))
            with patch.object(audit, 'REPLAY', check.replay_script(g)):
                proof[mode].update(actuator=audit.receipts(rows, roster.alternate(g)))
                ends[mode] = stop.settle(rows, roster.alternate(g))
        if index < 16:
            row, = check.compare(g, batch, ends)
            row['slow'] = (g < 2) != bool(index//4%2)
            row['forecast'] = forecast(batch['prior'][0], bank)
        else:
            assert r['level'] is None and not any(t['started'] for t in r['trace'])
            row = dict(seed=r['seed'], level=None)
    with (ROOT/f'check-{index}.json').open('x') as f:
        json.dump(dict(row=row, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')
    print('verified', index, flush=True)


def finish():
    files = [ROOT/f'check-{i}.json' for i in range(20)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [d['row'] for d in data[:16]]
    assert len(set(r['seed'] for r in rows)) == 16 and all(r['level'] for r in rows)
    stats = check.report(rows, MODES)
    for mode in MODES:
        s = stats[mode]
        s['forecast'] = float(np.mean([np.mean(r['forecast'][mode]) for r in rows if r['forecast']]))
        s['updates'] = sum(d['proof'][mode]['updates'] for d in data[:16])
        for field in ('hits', 'high'):
            d = np.array([r['table'][field]-r[mode][field] for r in rows])
            s['table_vs_'+field] = dict(gains=int(d.clip(min=0).sum()), losses=int(-d.clip(max=0).sum()),
                                        omit_best=int(d.sum()-d.max()))
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats, cpu=sum(d['cpu'] for d in data)+check.past.job.base.cpu(),
                       pins=src.pins([*files, Path(__file__)])), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1])) if len(sys.argv)>1 else finish()
