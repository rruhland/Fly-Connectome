"""CL1437. Compare the historical selector with equal weights at matched strength."""

from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import learned_transfer_score as previous, matched_transfer

ROOT = Path('artifacts/cl1437_matched_transfer')
ORDERS = ('table60_sim', 'table60_desk')
METHODS = previous.METHODS + ('matched',)


class Memory(previous.Memory):
    def tick(self, u, q):
        forecasts = super().tick(u, q)
        archive = self.memory
        if not archive.past:
            forecasts['matched'] = forecasts['reset']
            return forecasts
        trace = archive.trace
        prior = matched_transfer.matched_prior(archive.history, self.importance[0])
        coef = previous.run.baseline.solve(trace.stats + prior)
        forecasts['matched'] = (coef * trace.pending).sum(axis=-1)
        return forecasts


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_old(runs, expected):
    for current, archived in zip(runs, expected, strict=True):
        assert current.keys() == archived.keys()
        for block, reference in archived.items():
            for row, old in zip(current[block], reference, strict=True):
                assert (row['key'], row['n']) == (old['key'], old['n'])
                for field in ('early', 'all', 'found', 'false'):
                    np.testing.assert_allclose(row[field][:-1], old[field], rtol=0, atol=1.e-12)


def paired(runs, block):
    learn, matched = METHODS.index('learn'), METHODS.index('matched')
    changes = [
        [row['all'][learn] - row['all'][matched] for row in group[block]]
        for group in runs
    ]
    mean_changes = [
        float(np.average(delta, weights=[row['n'] for row in group[block]]))
        for delta, group in zip(changes, runs, strict=True)
    ]
    values = np.concatenate(changes)
    return dict(
        history_mae_deltas=mean_changes,
        selector_wins=int((values < -1.e-12).sum()),
        matched_wins=int((values > 1.e-12).sum()),
        ties=int((abs(values) <= 1.e-12).sum()),
        distinct_motions=len({row['key'] for group in runs for row in group[block]}),
    )


def main():
    start = process_time()
    source = previous.ROOT / 'results.json'
    archived = json.loads(source.read_text())
    for name, expected in archived['pins'].items():
        assert digest(Path(name)) == expected, name
    files = {Path(__file__), Path(matched_transfer.__file__), source, ROOT / 'PROTOCOL.md'}
    files.update(map(Path, archived['pins']))
    scoring = previous.old
    groups, evidence = scoring.inputs(files)
    assert evidence == archived['recordings']
    original_law = scoring.law
    law = SimpleNamespace(Archive=Memory, empty=original_law.empty, solve=original_law.solve,
                          COUNT=original_law.COUNT)
    runs, stats, contrasts = {}, {}, {}
    learn, matched = METHODS.index('learn'), METHODS.index('matched')
    with patch.multiple(scoring, law=law, METHODS=METHODS):
        for order in ORDERS:
            data = [scoring.stream(scoring.previous.blocks(*group, 1, order.endswith('desk')))
                    for group in groups]
            check_old(data, archived['runs'][order])
            runs[order], stats[order] = data, scoring.summarize(data)
            contrasts[order] = {block: paired(data, block) for block in stats[order]}
            print(order, {k: [round(v['all'][i], 6) for i in (learn, matched)]
                          for k, v in stats[order].items() if k.endswith('return')}, flush=True)
    gate = all(row['all'][learn] < row['all'][matched]
               for order in stats.values() for block, row in order.items() if block.endswith('return'))
    pins = {str(path.resolve().relative_to(Path.cwd())): digest(path) for path in sorted(files)}
    result = dict(stats=stats, contrasts=contrasts, runs=runs, methods=METHODS, gate=gate,
                  recordings=evidence, pins=pins, cpu=process_time() - start)
    (ROOT / 'results.json').write_text(json.dumps(result, allow_nan=False) + '\n')
    print(gate, result['cpu'], flush=True)


if __name__ == '__main__':
    main()
