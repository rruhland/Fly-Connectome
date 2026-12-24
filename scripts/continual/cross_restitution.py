"""CL765. Retrospective physics replay with the source commands and stop timing."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from . import (common_lift, exposure_play as play, first_repeat, lift_interval,
               rebound_switch as switch, tool_prior)
from .exposure_score import active
from .rebound_switch_score import common

ROOT = Path('artifacts/cl765_cross_restitution')
PANELS = (tool_prior, common_lift, switch)
CUTOFF = 60


def sources(panel, i):
    """Verify the original raw part and all offered identities before any replay."""
    path = panel.ROOT/f'part-{i}.json.gz'
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == json.loads((panel.ROOT/'results.json').read_text())['hashes'][str(path)]
    rows = play.read(path)
    if panel is switch:
        for r, (key, level) in zip(rows, switch.cases(i), strict=True):
            assert all(r[k] == v for k, v in key.items())
            assert r['role'] == 'gradual' and r['level'] == level
        for low, high in zip(rows[::2], rows[1::2], strict=True):
            common(low, high)
    else:
        for r, (key, role) in zip(rows, lift_interval.plans(i, panel), strict=True):
            assert all(r[k] == v for k, v in key.items()) and r['role'] == role
    return rows, str(path), digest


def snapshot(hits, end):
    flags = [bool(active(h)) for h in hits]
    return dict(hits=len(hits), active=sum(flags), pair=flags[1:3] == [True]*2,
                triple=flags[1:4] == [True]*3, end=end,
                target_hits=sum(ok and abs(float(h['rise'])*1000-160) <= 20
                                for h, ok in zip(hits, flags, strict=True)),
                third_mm_s=1000*hits[2]['speed'] if len(hits) >= 3 else None)


def changes(before, after):
    """A last rise can change qualification even if no new collision occurs."""
    assert len(before) <= len(after)
    for i, h in enumerate(after):
        prev = before[i] if i < len(before) else None
        if prev is not None:
            assert prev['rise'] <= h['rise'] and dict(prev, rise=h['rise']) == h
            if prev == h:
                continue
        yield dict(hit=i+1, time=h['time'], speed_mm_s=1000*h['speed'],
                   exact_mm=1000*prev['rise'] if prev else None, inclusive_mm=1000*h['rise'])


def replay(r, engine):
    """Feed the original packets once. Share each pose substep across both laws."""
    levels = switch.LEVELS if 'level' in r else (None,)
    rig = first_repeat.rig_for(r['mode'], r['flex'])[0]
    worlds = {}
    for level in levels:
        cls = play.desk.World if level is None else switch.law(level)
        w = worlds[level] = cls(rig, r['seed'], 'drop')
        if r['swap']:
            w.flex.omega *= 1.27
    step = first_repeat.exchange(engine, r['sign'], r['swap'])
    exact = {}
    for i, t in zip(range(-15, CUTOFF+1), r['trace'], strict=True):
        assert t['i'] == i
        out = step(r['role'] if i == -15 else None, t['obs'])
        steps = out.pop('steps')
        assert all(t[k] == v for k, v in out.items())
        for level, w in worlds.items():
            if i == CUTOFF:
                # advance(i) integrates to (i+1)/30. Capture the mutable rise now.
                assert w.times[-1] == 2.
                exact[level] = deepcopy(w.hits), w.end
            w.advance(i, steps)
    original = worlds[r.get('level')]
    assert original.hits == r['contacts'] and original.end == r['end']
    records = []
    for level, w in worlds.items():
        assert abs(w.times[-1] - 61/30) < 1.e-12
        if level is not None:
            assert w.hits[0] == original.hits[0]
            assert all(w.hits[1][k] == original.hits[1][k] for k in ('time', 'speed', 'radius', 'z'))
        hits, end = exact[level]
        records.append(dict(seed=r['seed'], flex=r['flex'], role=r['role'],
                            commands=r.get('level'), physics=level,
                            exact=snapshot(hits, end), inclusive=snapshot(w.hits, w.end),
                            last_interval=list(changes(hits, w.hits))))
    return records


def summarize(rows, clock):
    data = [r[clock] for r in rows]
    speeds = [s['third_mm_s'] for s in data if s['third_mm_s'] is not None]
    return dict(n=len(data), open=sum(s['end'] is None for s in data),
                third_n=len(speeds), third_mm_s=median(speeds) if speeds else None,
                **{k: sum(s[k] for s in data) for k in ('hits', 'active', 'target_hits', 'pair', 'triple')})


def compare(a, b):
    """Gains and displacements from A to B on the same release and blade."""
    assert [(r['seed'], r['flex']) for r in a] == [(r['seed'], r['flex']) for r in b]
    result = {}
    for key in ('pair', 'triple'):
        delta = [y['exact'][key] - x['exact'][key] for x, y in zip(a, b, strict=True)]
        result[key] = dict(gains=delta.count(1), losses=delta.count(-1),
                           rigid=sum(d for d, r in zip(delta, a) if not r['flex']),
                           flex=sum(d for d, r in zip(delta, a) if r['flex']))
    return result


def part(i):
    start = process_time()
    records, hashes = [], {}
    for panel in PANELS:
        rows, path, digest = sources(panel, i)
        hashes[path] = digest
        script = tool_prior.SCRIPT if panel is tool_prior else common_lift.SCRIPT
        with play.engine(script) as engine:
            for row in rows:
                records.extend(replay(row, engine))
    return records, hashes, process_time()-start


def group(r):
    if r['commands'] is None:
        return r['role']
    return f"{r['commands']:.2f}/{r['physics']:.2f}"


def report(records):
    groups = defaultdict(list)
    for r in records:
        groups[group(r)].append(r)
    assert len(groups) == 12
    scores = {}
    for key, g in groups.items():
        assert len(g) == len({(r['seed'], r['flex']) for r in g}) == 24
        scores[key] = {clock: summarize(g, clock) for clock in ('exact', 'inclusive')}
    contrasts = {}
    for a, b in [('0.70/0.70', '0.70/0.84'), ('0.84/0.70', '0.84/0.84'),
                 ('0.70/0.70', '0.84/0.70'), ('0.70/0.84', '0.84/0.84'),
                 ('0.70/0.70', '0.84/0.84')]:
        contrasts[f'{a} to {b}'] = compare(groups[a], groups[b])
    return dict(scores=scores, contrasts=contrasts)


def main():
    records, hashes, cpu = [], {}, 0.
    with ProcessPoolExecutor(2) as pool:
        for rows, sources_used, seconds in pool.map(part, range(4)):
            records.extend(rows)
            hashes.update(sources_used)
            cpu += seconds
    result = dict(report(records), records=records, hashes=hashes)
    ROOT.mkdir(exist_ok=True)
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    for key, clocks in result['scores'].items():
        print(key, clocks)
    print(result['contrasts'])
    print('Python worker CPU seconds', cpu)


if __name__ == '__main__':
    main()
