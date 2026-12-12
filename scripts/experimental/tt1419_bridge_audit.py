"""Check live TT1418 scores and compare paired first trajectories and controls."""
from pathlib import Path

from . import tt1418_bridged_play as play
from .tt4_transfer_trial import _hash, _read, _write

pairs, audit = play.pairs, play.review.audit


def report():
    deck = pairs.checked()
    plan = _read(play.PLAN)
    assert plan['indices'] == list(pairs.INDICES) and plan['cap'] == pairs.CAP
    for spec in (plan, _read(play.review.ROOT/'summary.json')):
        assert all(_hash(Path(k)) == v for k, v in spec['pins'].items())
    keys = ('planes', 'bridge')
    data = {k:dict(scores=[], censored=[]) for k in keys}
    points = {k:[] for k in keys}
    matches = []
    for i in pairs.INDICES:
        old = pairs.path('planes', i)
        new = play.ROOT/f'bridge-{i:02}.json.gz'
        a, b = _read(old), _read(new)
        assert a['hardware'] == b['hardware'] and a['fit'] == b['fit'] == _hash(play.rig.J.FIT)
        assert a['before'] == b['before'] == audit.digest(_read(pairs.START))
        for k, g, p in zip(keys, (a,b), (pairs.PLAN,play.PLAN), strict=True):
            assert g['protocol'] == _hash(p) and g['role'] == k and g['index'] == i
            points[k].append(audit.audit(g, deck, pairs.CAP))
            data[k]['scores'].append(g['returns'])
            data[k]['censored'].append(g['points'][-1]['reason'] == 'cap')
        first = next((t for t,(x,y) in enumerate(zip(a['points'][0]['actions'],
                        b['points'][0]['actions'])) if x != y), None)
        matches.append(dict(id=deck['assessment'][i]['id'], first_different_command=first,
                            previous=_hash(old), current=_hash(new)))
    return dict(script=_hash(Path(__file__)), matches=matches, outcomes=data,
                first_delivery=audit.pair(*keys, data, points))


if __name__ == '__main__':
    result = report()
    print(result)
    _write(play.ROOT/'summary.json', result)
