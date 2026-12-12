"""Matched TT1180 and TT1340 physical racket departures on earlier earned returns."""
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1226_height_probe as probe, tt1340_brush_partner as brush, tt1315_spin_audit as spin
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1341_brush_probe')
N = 8
replay = probe.replay


def state(row, source='far'):
    e = row[source]
    return [e['velocity'], e['spin']]


def component(row, group, source='far'):
    return float(brush.projected(*np.asarray(state(row, source)), group))


def evaluate(arm, cases, historical, group):
    rows = []
    ctx = probe.control(arm) if group == 'control' else brush.enabled(arm, request=group)
    with ctx:
        for (f, i, pt), ref in zip(cases, historical, strict=True):
            row = dict(source=f, point_index=i, **replay.replay(arm, pt))
            if any(row[k] != ref[k] for k in ('source', 'point_index', 'id', 'steps', 'prefix')):
                raise ValueError('Historical launch or arm return changed')
            if row['request']['target'] != ref['request']['target']:
                raise ValueError('Changed TT1180 placement or pace request')
            if group == 'control' and row['actual_at_target'] != ref['actual_at_target']:
                raise ValueError('Did not reproduce the TT1226 control')
            if row['switch'] and 'bounce' in row:
                bounce = row['bounce']['time']
                row['far'] = next(e for e in row['events'] if e['time'] < bounce and
                                  e.get('collider') == 'rival_racket' and e['kind'] == 'separation')
                row['table'] = next(e for e in row['events'] if e['time'] > bounce and
                                    e.get('collider') == 'table' and e['kind'] == 'separation')
            rows.append(row)
    return rows


def describe(rows, group):
    legal = [r for r in rows if 'table' in r]
    report = replay.summary(rows)
    del report['baseline']
    brushed = [r for r in legal if 'signed_component' in (r['request'].get('preview') or {})]
    report.update(brush_selected=len(brushed))
    for source in ('far', 'table'):
        events = [state(r, source) for r in legal]
        report[source] = spin.stats(events) if events else None
        if group != 'control' and events:
            vals = [component(r, group, source) for r in legal]
            report[source]['requested_axis'] = dict(quantiles=spin.quantiles(vals),
                correct=sum(v > 0. for v in vals), at_least_20=sum(v >= 20. for v in vals))
    if brushed:
        report['projection_error'] = spin.quantiles([abs(component(r, group) -
            r['request']['preview']['signed_component']) for r in brushed])
    return report


def contrasts(rows):
    result = {}
    for positive, negative in [('top', 'back'), ('side+', 'side-')]:
        pairs = [(a, b) for a, b in zip(rows[positive], rows[negative], strict=True)
                 if 'table' in a and 'table' in b]
        for source in ('far', 'table'):
            x = np.array([[component(a, positive, source), component(b, negative, source)]
                          for a, b in pairs])
            if len(x):
                result[f'{positive}_{source}'] = dict(n=len(x), correct_both=int(np.all(x>0., axis=1).sum()),
                    strong_both=int(np.all(x>=20., axis=1).sum()),
                    signed_span=spin.quantiles(x.sum(axis=1)))
    return result


def run(a):
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    sources, cases = replay.inputs()
    cases = cases[:N]
    path = probe.ROOT/'pairs.json.gz'
    if _hash(path) != _read(probe.ROOT/'summary.json')['pairs']:
        raise ValueError('Changed TT1226 reference')
    historical = _read(path)['rows']['switch'][:N]
    pins = {f:sources[f] for f, _, _ in cases}
    pins[str(path)] = _hash(path)
    for m in (probe, replay, brush, spin, brush.switch, brush.search, brush.plant, brush.search.guard):
        f = Path(m.__file__).resolve().relative_to(Path.cwd())
        pins[str(f)] = _hash(f)
    rows, report = {}, {}
    for group in ('control', *brush.DIRECTIONS):
        measured = evaluate(a, cases, historical, group)
        rows[group] = measured
        stats = report[group] = describe(measured, group)
        print(group, stats['switch']['answers'], stats['brush_selected'], stats['actual_support'],
              stats['far']['spin_rad_s'], stats['far'].get('requested_axis'),
              stats['absolute_error'], round(process_time()-start, 2), flush=True)
    out = ROOT/'matched.json.gz'
    _write(out, dict(pins=pins, rows=rows))
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), tape=_hash(out),
                                    groups=report, contrasts=contrasts(rows)))


if __name__ == '__main__':
    G = replay.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), replay.native.court(ready) as (court, _),
          replay.trial.course(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
