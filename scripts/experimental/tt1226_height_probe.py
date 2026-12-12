"""Compare measured opportunities on the first 16 TT1181 historical prefixes."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1181_switch_replay as replay, tt1225_height_wings as trial
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1226_height_probe')
N = 16
switch = trial.switch


def classify(xyz):
    x, _, z = xyz
    if z >= trial.HEIGHT:
        return 'high'
    if abs(x) >= trial.WIDTH:
        return 'left' if x < 0. else 'right'
    return 'other'


def observed(path, touch):
    """Match TT1015/TT1235 on the actual uninterrupted portion of the flight."""
    proofs = switch.cells.atlas().scan(path) if len(path) >= 2 else []
    if len(path) >= 2 and not proofs and not touch:
        atlas = switch.cells.stock.atlas()
        extra = atlas.inner.screen(path)
        for sector in switch.cells.stock.BOUNDS:
            if extra is None:
                extra = atlas.screen(path, sector)
        if extra:
            proofs.append(extra)
    categories = {classify(proof['state'][1:4]) for proof in proofs}
    if touch:
        categories.add(classify(touch['ball']))
    return proofs, sorted(categories - {'other'})


def measure(a, pt):
    trace = []
    original = a._contacts

    def record(incoming):
        original(incoming)
        if a._last_hitter == -1 and a.rival_returns == 2 and a._received_bounce:
            trace.append([float(a.data.time), *a.ball, *a.velocity])

    with patch.object(a, '_contacts', record):
        row = replay.replay(a, pt)
    req = row['request']
    row.update(requested=trial.kind(req['target']), special=[], expanded=[], deep=None,
               projected=(req.get('preview') or {}).get('extreme', False))
    if not row['switch']:
        return row
    events = row['events']
    leave = next(e['time'] for e in events if e['kind'] == 'separation' and e['collider'] == 'rival_racket')
    release = next((e['time'] for e in events if e['kind'] == 'separation'
                    and e['collider'] == 'table' and e['time'] > row['bounce']['time']), np.inf)
    stop = next((e['time'] for e in events if e['time'] > leave and e['kind'] in ('contact', 'point')), np.inf)
    flight = np.array([s for s in trace if release <= s[0] < stop]).reshape(-1, 7)
    flight[:, 0] -= leave
    proofs, categories = observed(flight, row.get('contact'))
    # Additional TT261 witnesses for non-central trajectories. Keep them
    # separate when the TT1235 census would stop at a TT273 or TT256 crossing.
    extra = {s:w for s in ('high', 'left', 'right') if (w := trial.special(flight, s))}
    row.update(proofs=proofs, special=categories, expanded=sorted(set(categories).union(extra)),
               full_search=extra, deep=replay.at_depth(flight, -1.4), path=flight.tolist())
    return row


def summary(rows):
    summary = replay.summary(rows)
    del summary['baseline']
    return dict(**summary, requests=dict(Counter(r['requested'] for r in rows)),
                preview=sum(r['projected'] for r in rows),
                observed=dict(Counter(s for r in rows for s in r['special'])),
                expanded=dict(Counter(s for r in rows for s in r['expanded'])),
                deep=dict(Counter(classify(r['deep'][1:4]) if r['deep'] else 'missing' for r in rows)),
                near_line=dict(Counter(classify([r['switch']['v']['x'], -1.1, r['switch']['v']['z']])
                          if r['switch'] and r['switch']['v'] else 'missing' for r in rows)))


@contextmanager
def control(a):
    with switch.enabled(a), trial.guard.enabled(a):
        yield


def run(a):
    start = process_time()
    ROOT.mkdir(exist_ok=True)
    files, cases = replay.inputs()
    old = replay.ROOT/'replies.json.gz'
    if _hash(old) != _read(replay.ROOT/'summary.json')['replies']:
        raise ValueError('Changed historical tapes')
    cases = cases[:N]
    earlier = _read(old)[:N]
    pins = {f:files[f] for f, _, _ in cases}
    pins[str(old)] = _hash(old)
    for module in (trial, replay, switch, trial.guard):
        path = Path(module.__file__).resolve().relative_to(Path.cwd())
        pins[str(path)] = _hash(path)
    rows = {}
    for label, context in [('switch', control), ('height_wings', trial.enabled)]:
        with context(a):
            current = []
            for (source, idx, pt), archived in zip(cases, earlier, strict=True):
                row = dict(source=source, point_index=idx, **measure(a, pt))
                if any(row[k] != archived[k] for k in ('source', 'id', 'point_index', 'steps', 'prefix')):
                    raise ValueError('Changed paid arm return')
                if label == 'switch' and row['actual_at_target'] != archived['actual_at_target']:
                    raise ValueError('Original achieved arrival changed')
                current.append(row)
            rows[label] = current
            print(label, summary(current), round(process_time()-start, 2), flush=True)
    path = ROOT/'pairs.json.gz'
    _write(path, dict(pins=pins, rows=rows))
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), pairs=_hash(path),
           results={k:summary(v) for k, v in rows.items()}))


if __name__ == '__main__':
    G = replay.G
    ready = _read(G.S.C.NEAR.source.PLAN)['ready']
    with (G.S.C.speed.fast_court(), replay.native.court(ready) as (court, _),
          replay.trial.course(court), G.S.C.NEAR.local.partner.enabled([])):
        run(court)
