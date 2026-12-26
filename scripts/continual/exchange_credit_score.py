"""CL1560. Verify every issued decision and separate immediate from carried learning."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import exchange_credit as exp, flight_switch_score as check
from .flight_switch_score import score
from .exchange_credit import ROOT, PLAYERS, job, run, FRAME


def change(a, b):
    for t, u in zip(a['trace'], b['trace']):
        if t['issued'] != u['issued']:
            return t['i']
    return None


def group(g, data, files):
    p = run.ROOT / f'cost-{g}.json'
    files.append(p)
    data['instant'] = json.loads(p.read_bytes())['receipts']['both']['zero']
    batch, proof = {}, {}
    for player in PLAYERS:
        path = exp.path(g, player)
        files.append(path)
        rows = batch[player] = json.loads(gzip.decompress(path.read_bytes()))
        with (run.baseline.config('instant'), patch.multiple(job, FIRST=run.FIRST, HEIGHTS=run.HEIGHTS,
                OFFERS=run.OFFERS, launch=run.launch, level=lambda g,j: None if j==8 else .62),
              patch.object(score.old, 'OFFERS', run.OFFERS)):
            commands, receipts = score.old.verify(rows, g, FRAME, player)
        for r, frames in zip(rows, data[player]['frames'], strict=True):
            score.timing.verify(r, frames, FRAME)
        proof[player] = dict(commands=commands, receipts=receipts,
                             mechanical=check.mechanical('both', rows, data[player]['contacts']))
    assert batch['instant'][0] == batch['reset'][0]
    results = []
    for i, offer in enumerate(run.OFFERS):
        arms = {k: a[i] for k, a in batch.items()}
        shared = set.intersection(*(score.audit.interval(r) for r in arms.values()))
        ref = arms['instant']
        out = dict(seed=ref['seed'], level=ref['level'], offer=offer)
        for k, a in arms.items():
            assert a['seed'] == ref['seed'] and a['level'] == ref['level']
            out[k] = score.summarize(a, shared)
            out[k]['first_change'] = {p: change(a, b) for p,b in arms.items()}
        out['zero'] = out['instant']  # CL1551 aggregate reports gains relative to this field.
        results.append(out)
    return results, proof


def compare(rows, stats, left, right):
    a, b = stats[left], stats[right]
    net = np.subtract(a['setups'], b['setups'])
    play = [r for r in rows if r['level'] is not None]
    return dict(net=int(net.sum()), without_best=int(net.sum()-max(0, net.max())),
        gained=[r['seed'] for r in play if r[left]['hits'] > r[right]['hits']],
        lost=[r['seed'] for r in play if r[left]['hits'] < r[right]['hits']],
        lost_pair=[r['seed'] for r in play if r[left]['hits'] < 2 <= r[right]['hits']],
        changed=[r['seed'] for r in play if r[left]['first_change'][right] is not None],
        rapid=int(a['movement']['measured']['fast']-b['movement']['measured']['fast']))


def main():
    files = [Path(__file__), Path(check.__file__), Path(score.__file__)]
    cost, receipts = score.load_costs(ROOT, files)
    rows, proof = [], []
    for g, data in enumerate(receipts):
        group_rows, evidence = group(g, data, files)
        rows.extend(group_rows)
        proof.append(evidence)
        print(g, evidence, flush=True)
    stats = score.aggregate(rows, PLAYERS)
    for r in rows:
        del r['zero']
    prior = json.loads((run.ROOT / 'results.json').read_bytes())['panels']['both']['stats']['zero']
    assert prior['runs'] == stats['instant']['runs']
    contrasts = {f'{a}_{b}': compare(rows, stats, a, b)
                 for a, b in [('instant','reset'), ('instant','fixed'), ('reset','fixed')]}
    print(contrasts, flush=True)
    with (ROOT / 'results.json').open('x') as out:
        json.dump(dict(pins=job.law.source.pins(files), generation=cost, audit=job.base.cpu(),
                       rows=rows, stats=stats, contrasts=contrasts, proof=proof), out, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
