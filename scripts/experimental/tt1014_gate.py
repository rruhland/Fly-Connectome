"""Persist TT1013 carried eligibility decisions separately from their history."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

from . import tt1013_risk_transfer as R
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1014_gate')
PLAN = ROOT / 'protocol.json'
BANK = ROOT / 'optical.npy'
CHECKPOINT = ROOT / 'gate.json'


def state(gate):
    return dict(mass=gate.mass.tolist(), labels=gate.labels.tolist())


def restore(saved):
    gate = R.Risk()
    mass, labels = (np.array(saved[name], dtype=float) for name in ('mass', 'labels'))
    if mass.shape != gate.mass.shape or labels.shape != gate.labels.shape:
        raise ValueError('Mismatched risk state')
    if not np.isfinite(mass).all() or not np.isfinite(labels).all():
        raise ValueError('Non-finite risk state')
    gate.mass, gate.labels = mass, labels
    return gate


def load(name='carry'):
    """'trained' is before TT969. 'carry' includes TT1013's 119 selected responses."""
    return restore(_read(CHECKPOINT)[name])


def support():
    """Input is TT830.view(x6) divided by the first six TT976 units."""
    doc = _read(CHECKPOINT)
    assert _hash(BANK) == doc['bank']
    tree = cKDTree(np.load(BANK))

    def relative_distance(key):
        return float(tree.query(key, k=5)[0][-1] / doc['cutoff'])
    return relative_distance


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__).resolve().relative_to(Path.cwd()), R.PLAN,
             R.ROOT/'summary.json', R.TEST/'summary.json', R.SUPPORT/'summary.json']
    _write(PLAN, dict(pins={str(f): _hash(f) for f in files},
        method='Export TT1013 training and carried endpoints. Reconstruct all '
        '119 scaled +6 optical cues from the TT969 camera observations. '
        'Verify agreement on every chosen intervention and award using only '
        'the offered action and TT1013 callback. For matched evidence, '
        'filter previous observations of the same chosen-action history '
        'by outcome and withhold each earlier launch in turn. Reassess '
        'the immediate selection without allowing these changes to alter '
        'the factual training history. No thresholds, retuning or new '
        'game claims.'))


def train():
    gate = R.Risk()
    for _, x, _, _, y in R.archives(R.TRAIN, 'practice'):
        gate.observe(x, 0, 1-y[0])
        gate.observe(x, 1, 1-y[1:].mean())
    return gate


def optical_keys():
    from . import tt830_low_sighting as H, so101_phase as phase
    for game in _read(R.TEST/'protocol.json')['games']:
        for pt in _read(Path(game))['points']:
            for k,w in enumerate(pt['windows']):
                yield (pt['card']['id'], k), H.view(w['ticks'][6]['x'])/phase.SCALE[:6]


def matched(trained, history, x, offered, y):
    # These ablations never contribute to another action or a model checkpoint.
    def award(mode, withheld=None):
        g = restore(trained)
        for key, f, a, paid in history:
            if key[0] == withheld or mode == ('errors' if paid else 'wins'):
                continue
            g.observe(f, a, 1-paid)
        return int(y[int(g.choose(x, offered))])
    earlier = sorted({key[0] for key, *_ in history})
    return dict(wins=award('wins'), errors=award('errors'), previous=len(earlier),
                lost_without=[j for j in earlier if not award('all', j)])


def run():
    assert all(_hash(Path(f)) == h for f,h in _read(PLAN)['pins'].items())
    assert all(_hash(Path(f)) == h for f,h in _read(R.PLAN)['pins'].items())
    audit = _read(R.ROOT/'summary.json')
    assert _hash(R.TEST/'summary.json') == audit['test']
    source = _read(R.SUPPORT/'summary.json')
    readings = _read(R.SUPPORT/'observations.json.gz')
    cutoff = source['report']['6-6']['standard']['cutoff']
    keys = dict(optical_keys())
    for r in readings['mixed']:
        np.testing.assert_array_equal(keys[r['launch'], r['leg']], r['6'][:6])
    base = [r['6'][:6] for r in readings['base']]
    np.save(BANK, np.asarray(base, dtype='<f8'))
    gate = train()
    doc = dict(protocol=_hash(PLAN), trained=state(gate), bank=_hash(BANK), cutoff=cutoff)
    distance = cKDTree(base)
    history, decisions = [], []
    raw = {(pt['card']['id'],r['k']): r['packet']
           for i,game in enumerate(_read(R.TEST/'protocol.json')['games'])
           for r in _read(R.TEST/f'game-{i:02}.json.gz')['rows']
           for pt in [_read(Path(game))['points'][r['j']]]}
    rows = R.archives(R.TEST, 'mixed')
    for (key, vector, offered, _, y), prior in zip(rows, audit['paths']['carry'], strict=True):
        ratio = distance.query(keys[key], k=5)[0][-1]/cutoff
        x = R.feature(raw[key], ratio)
        np.testing.assert_array_equal(x, vector)
        a = int(gate.choose(x, offered))
        paid = int(y[a])
        assert (list(key), a, paid) == (prior['key'], prior['action'], prior['paid'])
        if y[0] != y[1]:
            decisions.append(dict(key=key, base=int(y[0]), paid=paid,
                                  **matched(doc['trained'], history, x, offered, y)))
        gate.observe(x, a, 1-paid)
        history.append((key, x, a, paid))
    doc['carry'] = state(gate)
    _write(CHECKPOINT, doc)
    assert state(load()) == state(gate)
    check = support()
    assert all(check(keys[r['launch'], r['leg']]) == r['6-6']/cutoff for r in readings['mixed'])
    print(len(rows), decisions)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), checkpoint=_hash(CHECKPOINT),
                                     rows=len(rows), decisions=decisions))


if __name__ == '__main__':
    {'design': design, 'run': run}[sys.argv[1]]()
