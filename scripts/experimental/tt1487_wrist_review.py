"""Recount TT1485 games, compare matched first flights and isolate expired fits."""
from pathlib import Path

from . import tt1486_wrist_witness as witness
from .tt4_transfer_trial import _hash, _read, _write

study, optical = witness.study, witness.optical
audit = optical.audit
SUMMARY = study.ROOT/'summary.json'


def divergence(a, b):
    for j, (pa, pb) in enumerate(zip(a['points'], b['points'])):
        for t,(xa,xb) in enumerate(zip(pa['actions'], pb['actions'])):
            if xa != xb:
                assert pa['trace'][t]['evaluation'] == pb['trace'][t]['evaluation']
                return [j,t]
        assert pa['actions'] == pb['actions'] and pa['rgb'] == pb['rgb']
        assert pa['events'] == pb['events']
    assert len(a['points']) == len(b['points'])
    return None


def motion(game, evidence):
    assert len(game['points']) == len(evidence['points'])
    rows, edits = [], []
    for j, (pt, obs) in enumerate(zip(game['points'], evidence['points'], strict=True)):
        assert obs['rgb'] == pt['rgb']
        forecasts = optical.replay(obs['packets'], obs['stock'])
        for row, label in zip(forecasts, pt['trace'], strict=True):
            values = row['estimates']
            assert values['retained'] == label['estimates']['retained']
            if values['bridge'] != values['retained']:
                assert row['age']/60 > study.sensor.OUTPUT_LIMIT
                edits.append(dict(point=j, tick=row['t'], age=row['age'],
                                  fallback=values['retained'] is not None))
            row['evaluation'] = label['evaluation']
            rows.append(row)
    incoming = list(audit.inputs(dict(trace=rows,events=[])).values())
    return incoming, edits


def registry():
    root = study.ROOT
    files = _read(root/'sources.json.gz')
    internal = {f for d in root.parent.glob('tt[45][0-9][0-9]_*')
                for f in d.glob('**/fresh-*-stock.json.gz')} - set(map(Path, files))
    assert len(files)+len(internal) == _read(study.PLAN)['allocator_files']
    return dict(supplied=len(files), additional=len(internal))


def report():
    deck = study.checked()
    evidence = _read(witness.PUBLIC)
    assert evidence['protocol'] == _hash(study.PLAN) and len(evidence['games']) == study.N
    assert evidence['script'] == _hash(Path(witness.__file__))
    records = {k:dict(scores=[], censored=[], hashes=[], controls=0) for k in study.TRACKERS}
    points = {k:[] for k in records}
    first, matched, incoming = [], [], []
    for i, e in enumerate(evidence['games']):
        assert e['index'] == i and e['source'] == _hash(study.path('retained', i))
        games = {}
        for k,data in records.items():
            f = study.path(k,i)
            g = games[k] = _read(f)
            assert g['index'] == i and g['role'] == k and g['protocol'] == evidence['protocol']
            assert g['hardware'] == games['planes']['hardware']
            assert g['before'] == audit.digest(_read(study.pairs.START))
            assert g['fit'] == _hash(study.rig.J.FIT)
            points[k].append(audit.audit(g, deck, study.CAP))
            data['scores'].append(g['returns'])
            data['censored'].append(g['points'][-1]['reason']=='cap')
            data['hashes'].append(_hash(f))
            data['controls'] += sum(len(pt['actions']) for pt in g['points'])
        rows, changes = motion(games['retained'], e)
        incoming.extend(rows)
        differences = {k:divergence(games[k], games['retained']) for k in ('planes','bridge')}
        if differences['bridge'] is not None:
            assert changes and differences['bridge'] >= [changes[0]['point'], changes[0]['tick']]
        matched.append(dict(id=deck['assessment'][i]['id'], edits=changes,
                            first_command_change=differences, incoming=optical.describe(rows)))
        assert len({x[i][0] for x in points.values()}) == 1
        flights = {k:audit.inputs(x[i][1]) for k,x in points.items()}
        for t in sorted(set.intersection(*(set(r) for r in flights.values()))):
            actual = flights['retained'][t]['evaluation']
            assert all(r[t]['evaluation'] == actual for r in flights.values())
            first.append(dict(evaluation=actual, estimates={k:r[t]['estimates'][k] for k,r in flights.items()}))
    for d in records.values():
        d.update(total=sum(d['scores']), complete=d['censored'].count(False), zero=d['scores'].count(0))
    interventions = [r for r in incoming if r['estimates']['bridge'] != r['estimates']['retained']]
    return dict(script=_hash(Path(__file__)), protocol=_hash(study.PLAN), witness=_hash(witness.PUBLIC),
                registry=registry(), live=records, matched=matched, all_first=optical.describe(first),
                same_images=optical.describe(incoming), expired_incoming=optical.describe(interventions),
                pairs={k:audit.pair(k,'retained',records,points) for k in ('planes','bridge')})


if __name__ == '__main__':
    result = report()
    _write(SUMMARY, result)
    for k in ('live', 'all_first', 'same_images', 'expired_incoming'):
        print(k, result[k])
