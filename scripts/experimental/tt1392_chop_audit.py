"""Physical spin, pace and timing on earned TT1391 replies with the TT1366 control."""
from pathlib import Path

import numpy as np

from . import tt1367_spin_audit as audit, tt1391_chop_games as live
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1392_chop_audit')
control = live.control
metrics = audit.cadence.audit


def matched():
    result = []
    for i in _read(live.PLAN)['indices']:
        games = [_read(module.ROOT/f'prior-{i:02}.json.gz') for module in (control, live)]
        assert control.G.M.N.opening(games[0]) == control.G.M.N.opening(games[1])
        points = [next((p for p in game['points'] if len(p['placements']['delivered']) > 1), None)
                  for game in games]
        if None in points:
            result.append(dict(index=i, shared=False))
            continue
        a, b = [p['placements']['requested'][1] for p in points]
        same = (points[0]['shot'] == points[1]['shot'] and
                all(a[k] == b[k] for k in ('target', 'time_s', 'carriage', 'observed_ball',
                                            'observed_incoming', 'observed_spin')))
        result.append(dict(index=i, shared=same, style=b['style'],
                           paid=[p['credit'][1]['legal'] for p in points]))
    return result


def observations(module, report):
    lookup = {tuple(r['key']):r for r in report['records']}
    rows = []
    for i in _read(module.PLAN)['indices']:
        game = _read(module.ROOT/f'prior-{i:02}.json.gz')
        for t in audit.cadence.rows(game):
            j, leg = t['point'], t['leg']
            point = game['points'][j]
            req = point['placements']['requested'][leg]
            d = point['placements']['delivered'][leg]
            line = d['receive_line']
            value = next(v for v in metrics.offers(point) if v['i'] == leg)
            r = lookup.pop((i, j, leg))
            assert t['paid'] == r['paid'] == d['near_landed']
            style = req.get('style', 'normal')
            selected = req['selected_sector']
            implemented = 'post_component' in (req.get('preview') or {})
            pace = None if not line else -line['velocity'][1]
            side20 = abs(r['far'][2]) >= 20.
            tags = ['all', 'style_'+style, 'selected_'+selected]
            multi = (value['n'] or 0) >= 2
            fast = pace is not None and pace >= 3.9
            quick = t['near_pickup'] is not None and t['near_pickup'] < .15
            flags = dict(multiple=multi, fast=fast, short=quick, fast_deep='fast_deep' in r['groups'],
                         side20=side20, after_back20=r['table'][0] <= -20.,
                         fast_multi=fast and multi, short_multi=quick and multi,
                         side20_multi=side20 and multi, chop=style=='chop' and implemented,
                         drive=style=='drive' and implemented)
            row = dict(key=[i, j, leg], launch=point['card']['id'], paid=r['paid'], style=style,
                special=implemented, brush=req.get('brush'), far=r['far'], table=r['table'],
                pace=pace, changes=value['n'], delta=value['delta'], arm_interval=t['arm_interval'],
                pickup=t['near_pickup'], flight=t['in_flight'], contact=d['near_contact'] and d['near_contact']['ball'])
            if leg > 1:
                prev = rows[-1]
                assert prev['key'] == [i, j, leg-1] and prev['paid']
                gain = None if prev['pace'] is None or pace is None else pace-prev['pace']
                row.update(pace_gain=gain, flight_change=t['in_flight']-prev['flight'])
                flags['pair'] = True
                for source in ('far', 'table'):
                    spin = [r[source][k]-prev[source][k] for k in (0, 2)]
                    row[source+'_change'] = spin
                    reversal = any(audit.metrics.reversal(prev[source], r[source], 10))
                    strong = max(map(abs, spin)) >= 20.
                    flags.update({source+'_reversal10_multi':reversal and multi,
                        source+'_change20':strong, source+'_change20_multi':strong and multi,
                        source+'_change20_fast':strong and fast, source+'_change20_short':strong and quick,
                        source+'_change20_pace':strong and gain is not None and abs(gain) >= .90,
                        source+'_change20_pace_multi':strong and gain is not None and abs(gain) >= .90 and multi})
                if 'chop' in prev['groups']:
                    flags.update(follows_chop=True, follows_faster=gain is not None and gain > 0.,
                        follows_fast=fast, follows_short=quick, follows_threshold=gain is not None and gain >= .90,
                        follows_multi=multi, follows_drive=flags['drive'])
            tags.extend(k for k, v in flags.items() if v)
            rows.append(dict(row, groups=tags))
    assert not lookup
    return rows


def unanswered(module):
    missed = []
    for i in _read(module.PLAN)['indices']:
        game = _read(module.ROOT/f'prior-{i:02}.json.gz')
        for j, point in enumerate(game['points']):
            pl = point['placements']
            ds = pl['delivered']
            if not ds or not ds[-1]['near_landed']:
                continue
            k = len(ds)
            req = pl['requested'][k] if k < len(pl['requested']) else {}
            stamp = point['counted_times'][-1]
            end = next(e for e in point['events'] if e['kind'] == 'point')
            assert point['reason'] == 'opponent_miss'
            missed.append(dict(key=[i, j, k], launch=point['card']['id'], style=req.get('style'),
               brush=req.get('brush'), selected=req.get('selected_sector'),
               terminal=end['reason'], legal_to_end=end['time']-stamp,
               physical_contact=any(e['kind']=='contact' and e['side']==-1 and e['time']>stamp
                                    for e in point['events'])))
    return missed


def distribution(rows):
    groups = audit.metrics.summarize(rows)
    values = {}
    for tag in ('all', 'pair', 'chop', 'drive', 'follows_chop', 'far_change20_multi', 'table_change20_multi'):
        sample = [r for r in rows if tag in r['groups']]
        values[tag] = {k:metrics.quant(r.get(k) for r in sample)
                       for k in ('pace', 'arm_interval', 'flight', 'pickup', 'pace_gain', 'flight_change')}
    return dict(groups=groups, quantiles=values, rows=rows)


def run():
    ROOT.mkdir(exist_ok=True)
    pins = {}
    for m in (live, live.S, control, audit, audit.metrics, audit.cadence, metrics):
        path = Path(m.__file__).resolve().relative_to(Path.cwd())
        pins[str(path)] = _hash(path)
    for module in (control, live):
        for p in (module.PLAN, module.ROOT/'summary.json', module.ROOT/'switch.json', module.ROOT/'comparison.json'):
            pins[str(p)] = _hash(p)
    old = audit.ROOT/'summary.json'
    pins[str(old)] = _hash(old)
    prior, current = audit.inspect(control), audit.inspect(live)
    assert prior == _read(old)['current']
    for module, data in ((control, prior), (live, current)):
        data['simultaneous'] = distribution(observations(module, data))
        data['unanswered'] = unanswered(module)
        assert len(data['records']) + len(data['unanswered']) == data['scores']['total']
    gate = audit.gate(current)
    _write(ROOT/'summary.json', dict(pins=pins, script=_hash(Path(__file__)), prior=prior,
        current=current, matched=matched(), gate=gate, passed=all(gate.values())))
    print(current['scores'], current['groups'], gate)
    print(current['simultaneous']['groups'])


if __name__ == '__main__':
    run()
