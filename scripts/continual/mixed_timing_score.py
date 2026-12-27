"""CL1737. Reissue each actor and check selective timing memory independently."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import mixed_timing as sim, coupled_timing_score as replay
from .mixed_timing import ROOT, MODES
from .coupled_timing_score import study, check, arc, src, read, job


def verify(rows, mode):
    if mode in ('prior', 'adapt'):
        return study.verify(rows)
    if mode == 'start':
        first = replay.response(rows[0])
        with patch.object(replay, 'response', lambda _: first):
            return replay.verify(rows)
    return replay.verify(rows)


def block(g):
    timing = check.roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files = [Path(m.__file__) for m in (sim, study, replay, check, check.check, check.old, check.audit,
                                       check.repeat, check.stop, check.baseline, job.law, arc)]
    files.extend([timing, Path(__file__), Path(check.count.__code__.co_filename)])
    cost = 0.
    proof, batch, ends = {}, {}, {}
    with sim.config():
        for mode in MODES:
            f, p = ROOT/f'cost-{mode}-{g}.json', sim.path(g, mode)
            files.extend((f, p))
            rec = json.loads(f.read_bytes())
            cost += rec['cpu']
            rows = batch[mode] = read(p)
            proof[mode] = verify(rows, mode)
            proof[mode]['preparation'] = study.audit(rows, 'adapt' if mode in ('adapt', 'both', 'start') else 'prior')
            stats, ends[mode] = check.certify(g, mode, rows, rec, clock, sim)
            proof[mode].update(stats)
        checks = check.compare(g, batch, ends)
        for j, item in enumerate(checks):
            for k, rows in batch.items():
                item[k]['calibration'] = study.metrics(rows[j])
            if j == 0:
                for a, b in (('prior', 'adapt'), ('clock', 'both'), ('both', 'start')):
                    assert batch[a][j]['trace'] == batch[b][j]['trace']
                    assert batch[a][j]['contacts'] == batch[b][j]['contacts']
    print('verified', g, proof, flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks, proof=proof, cpu=cost+check.past.job.base.cpu(),
                       pins=src.pins(files)), f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    block(int(sys.argv[1])) if len(sys.argv) > 1 else study.finalize(sim)
