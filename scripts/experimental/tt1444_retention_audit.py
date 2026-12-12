"""Check first command divergence, scores and TT1443 intervention fidelity."""
from pathlib import Path

import numpy as np

from . import tt1442_retained_review as review, tt1443_stale_intervention as trial
from .tt4_transfer_trial import _hash, _read, _write

study, audit = trial.study, review.audit
pairs = study.pairs


def checked(deck, path, protocol, role, i):
    g = _read(path)
    assert g['index'] == i and g['role'] == role and g['protocol'] == _hash(protocol)
    assert g['before'] == audit.digest(_read(pairs.START)) and g['fit'] == _hash(study.rig.J.FIT)
    assert g['hardware'] == _read(pairs.path('planes', i))['hardware']
    return g, audit.audit(g, deck, pairs.CAP)


def first(a, b):
    x, y = a['points'][0]['actions'], b['points'][0]['actions']
    return next((t for t,(u,v) in enumerate(zip(x,y)) if u != v),
                None if len(x) == len(y) else min(len(x), len(y)))


def report():
    deck = trial.checked()
    data = {k:dict(scores=[], censored=[]) for k in review.KEYS}
    points = {k:[] for k in data}
    matches = []
    for i in pairs.INDICES:
        current = []
        files = [(pairs.path('planes', i), pairs.PLAN), (study.play.ROOT/f'bridge-{i:02}.json.gz',
                  study.play.PLAN), (study.path(i), study.PLAN)]
        for k,(path,protocol) in zip(review.KEYS, files, strict=True):
            g, proof = checked(deck, path, protocol, k, i)
            current.append(g)
            data[k]['scores'].append(g['returns'])
            data[k]['censored'].append(g['points'][-1]['reason'] == 'cap')
            points[k].append(proof)
        a,b,c = current
        matches.append(dict(id=deck['assessment'][i]['id'], first_vs_planes=first(a,c),
                            first_vs_bridge=first(b,c), game=_hash(study.path(i))))
    comparisons = {k:audit.pair(k, 'retained', data, points) for k in review.KEYS[:2]}
    base = _read(study.play.ROOT/'bridge-06.json.gz')
    kept = _read(study.path(trial.INDEX))
    experiments = {}
    for mask in trial.MASKS:
        path = trial.path(mask)
        game, _ = checked(deck, path, trial.PLAN, 'intervention', trial.INDEX)
        point, = game['points']
        assert game['mask'] == mask
        for bit, t, raw in zip(mask, trial.TICKS, game['raw'], strict=True):
            r = point['trace'][t]
            assert raw['tick'] == t and raw['age'] == t-72
            assert raw['estimate'] == base['points'][0]['trace'][t]['estimates']['bridge']
            assert r['evaluation'] == base['points'][0]['trace'][t]['evaluation']
            assert r['estimates']['intervention'] == (None if bit == '1' else raw['estimate'])
        if mask == '000':
            for field in ('actions','events','rgb','placements'):
                assert point[field] == base['points'][0][field]
        changed = first(base, game)
        assert changed is None or changed >= trial.TICKS[mask.index('1')]
        experiments[mask] = dict(hash=_hash(path), returns=game['returns'],
            reason=point['reason'], first_vs_bridge=changed, first_vs_retained=first(kept, game))
    error = [1000*np.linalg.norm(np.subtract(r['estimates']['bridge'][:3],r['evaluation'][:3]))
             for r in base['points'][0]['trace'][81:84]]
    return dict(script=_hash(Path(__file__)), protocols=[_hash(study.PLAN), _hash(trial.PLAN)],
                matches=matches, games=data, first_delivery=comparisons,
                stale_error_mm=error, suppress=experiments)


if __name__ == '__main__':
    result = report()
    _write(study.ROOT/'summary.json', result)
    print(result)
