"""CL1726. Reconstruct the learned Ready estimate separately from simulation."""
from contextlib import nullcontext
from pathlib import Path
import json
import sys

import numpy as np

from . import adaptive_level as sim, preparation_effect_score as practice
from .adaptive_level import base, arc, ROOT, MODES
from .preparation_effect_score import verify, check, src, read


def audit(rows, mode):
    observed = []
    requested = 0.
    for r in rows:
        c = r['cue']
        assert c['support'] == len(observed)
        np.testing.assert_allclose([c['shift'], c['estimate']-c['previous']],
                                   requested, rtol=0, atol=1e-12)
        value = arc.from_trace(r)[0]
        if value is not None:
            observed.append(np.clip(requested-value/sim.gain(), -2., 2.))
            target = MODES[mode]*np.mean([0., *observed])
            requested = float(np.clip(np.clip(target, requested-.8, requested+.8), -1.5, 1.5))
    return dict(flights=len(observed), updates=observed)


def metrics(row):
    c = row['cue']
    return dict(arc=arc.from_trace(row), shift=c.get('shift', 0.), estimate=c['estimate'],
                support=c.get('support', 0), pitch=sum(row['prefix']['origin'][1:4]),
                rest=row['angle']+sum(row['prefix']['prep'][-1]['encoder'][1:4]),
                actual=[t['outgoing'][1] for t in row['contacts'][:2]],
                active=sum(t['started'] and not t['stopped'] for t in row['trace']))


def block(g, driver):
    timing = check.roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files = [Path(m.__file__) for m in (sim, practice, check, check.check, check.old, check.audit,
                                       check.repeat, check.stop, check.baseline, check.job.law,
                                       arc, driver)]
    files.extend([timing, Path(__file__), Path(check.count.__code__.co_filename)])
    cost = 0.
    proof, batch, ends = {}, {}, {}
    with sim.config():
        for mode in driver.MODES:
            original = mode == 'prior' and driver.ROOT != ROOT
            run = sim if original else driver
            f, p = run.ROOT/f'cost-{mode}-{g}.json', run.path(g, mode)
            files.extend((f, p))
            rec = json.loads(f.read_bytes())
            if not original:
                cost += rec['cpu']
            rows = batch[mode] = read(p)
            proof[mode] = verify(rows)
            proof[mode].update((audit if run is sim else run.audit)(rows, mode))
            with (nullcontext() if run is sim else run.reissue(rows)):
                stats, ends[mode] = check.certify(g, mode, rows, rec, clock, run)
            proof[mode].update(stats)
        checks = check.compare(g, batch, ends)
        for j, item in enumerate(checks):
            for k, rows in batch.items():
                item[k]['calibration'] = metrics(rows[j])
                if j == 0:
                    assert rows[j]['trace'] == batch['prior'][j]['trace']
                    assert rows[j]['contacts'] == batch['prior'][j]['contacts']
    print('verified', g, proof, flush=True)
    with (driver.ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')


def summarize(rows, modes):
    out = {}
    for key, index in [('arc', 0), ('arc', 1), ('actual', 0), ('actual', 1), ('rest', None)]:
        def number(r, k):
            v = r[k]['calibration'][key]
            return v if index is None else v[index] if len(v) > index else None
        common = [r for r in rows if all(number(r, k) is not None for k in modes)]
        def mean(sel, k):
            return float(np.mean([abs(number(r, k)) for r in sel])) if sel else None
        out[key+str(index)] = dict(n=len(common), common=[r['seed'] for r in common],
            actors={k: dict(n=sum(number(r, k) is not None for r in rows),
                             all=mean([r for r in rows if number(r, k) is not None], k),
                             paired=mean(common, k),
                             groups=[mean([r for r in common if r['group'] == g], k) for g in range(4)],
                             wins=sum(abs(number(r, k)) < abs(number(r, 'prior')) for r in common))
                    for k in modes})
    return out


def finalize(driver):
    files = [driver.ROOT/f'check-{g}.json' for g in range(4)]
    blocks = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in blocks for r in d['rows']]
    assert len({r['seed'] for r in rows}) == len(rows) == 28
    stats = check.report(rows, driver.MODES)
    contrasts = {k: check.baseline.contrast(rows, 'prior', k) for k in driver.MODES if k != 'prior'}
    later = summarize([r for r in rows if r['level'] and r['offer']], driver.MODES)
    with (driver.ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats, contrasts=contrasts, later=later,
                       cpu=sum(d['cpu'] for d in blocks)+check.past.job.base.cpu(),
                       pins=src.pins([*files, Path(__file__), Path(driver.__file__)])), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1]), sim) if len(sys.argv) > 1 else finalize(sim)
