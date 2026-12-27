"""CL1727. Post hoc audit of the contexts where the alternate ending ran."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

ROOT = Path('artifacts/cl1727_strike_choice')
TRIALS = Path('artifacts/cl1696_early_refit/trials.json.gz')
SOURCE = ROOT/'results.json.gz'
PLAN = ROOT/'DIAGNOSIS.md'


def rank(pairs):
    """Probability of a smaller value for a win than for a loss."""
    good = [x for x, y in pairs if y]
    bad = [x for x, y in pairs if not y]
    if not good or not bad:
        return None
    return sum((x < y) + .5*(x == y) for x in good for y in bad)/(len(good)*len(bad))


def cell(row):
    return ('both_failed', 'gain', 'loss', 'both_won')[2*row['legal'][0]+row['legal'][1]]


def count(rows):
    return dict(Counter(cell(r) for r in rows))


def rankings(rows, disagree=False):
    out = dict(n=len(rows), wins=sum(r['legal'][1] for r in rows))
    for k in ('gap', 'radius', 'score'):
        sign = -1 if disagree and k == 'gap' else 1
        out[k] = rank([(r[k]*sign, r['legal'][1]) for r in rows])
    return out


def describe(rows):
    failed = [r for r in rows if not r['legal'][0]]
    legal = [r for r in rows if r['legal'][0]]
    disagreements = [r for r in rows if r['legal'][0] != r['legal'][1]]
    chosen = {mode: count([r for r in rows if r[mode]]) for mode in ('carry', 'frozen', 'fixed_refit')}
    p_bins = [count([r for r in rows if min(int(4*r['p']), 3) == i]) for i in range(4)]
    return dict(all=count(rows), selected=chosen, quartile_intervals=p_bins,
                ordinary_won=[sum(r['legal'][1] for r in legal), len(legal)],
                ordinary_failed=[sum(r['legal'][1] for r in failed), len(failed)],
                all_auc=rankings(rows), failed_auc=rankings(failed),
                disagreements_auc=rankings(disagreements, True))


def diagnose(data, native, j):
    warnings, observed = [], []
    for i, (row, old) in enumerate(zip(data['rows'], native, strict=True)):
        assert all(row[k] == old[k] for k in ('panel', 'id', 'leg'))
        if not old['fits']:
            continue
        r = dict(row)
        for mode in ('carry', 'frozen', 'fixed_refit'):
            r[mode] = data['decisions'][mode][i][0]
        _, r['p'], r['q'] = data['decisions']['carry'][i]
        r['radius'] = old['fits'][j][0]['radius']
        r['score'] = old['fits'][j][0]['score']
        r['previous_trials'] = len(observed)
        r['previous_both_failed'] = sum(cell(v) == 'both_failed' for v in observed)
        if r['carry']:
            observed.append(r)
        warnings.append(r)
    return dict(all=describe(warnings), panels={str(panel): describe(
        [r for r in warnings if r['panel'] == panel]) for panel in (914, 1102)}, rows=warnings)


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == '7ff40496a6756f597d10dc1e33d7b19aed37f3928df217dfb835255a2fb1f9cf'
    with gzip.open(SOURCE) as stream:
        results = json.load(stream)
    assert sha256(TRIALS.read_bytes()).hexdigest() == results['pins'][str(TRIALS)]
    with gzip.open(TRIALS) as stream:
        native = json.load(stream)['rows']
    out = {name: diagnose(results[name], native, j) for name, j in [('continual', 3), ('fixed', 1)]}
    out['pins'] = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
                   for p in (SOURCE, PLAN, Path(__file__))}
    out['cpu'] = process_time()
    with (ROOT/'diagnosis.json').open('x') as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write('\n')
    print(out['cpu'], process_time())


if __name__ == '__main__':
    main()
