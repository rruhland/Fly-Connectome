"""CL1778. Replay public Desk 65 and archived camera histories. Offline only."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess

from . import drop_response_check as eye

ROOT = Path('artifacts/cl1778_drop_response_check')
PROTOCOL = 'd0a9d9a86e38bb93cbb107bf0729b1b52b85ce315a12dad53b8c6dc3115bdb21'
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
LEVER = [-4.935509953355506, -5.402940663393266, -4.153562072358399]
PANELS = {f'{clock}-{style}': f'cl1546_desk_span/{clock}-{style}'
          for style in ('instant', 'constant') for clock in ('uniform', 'locked')}
PANELS['base'] = 'cl1519_preload_play/base'


def source(path, pins):
    blob = path.read_bytes()
    pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(blob).hexdigest()
    return blob


def desk(pins):
    def read(name):
        key = DESK + name + '.csv'
        data = subprocess.check_output(['git', 'show', key])
        pins[key] = sha256(data).hexdigest()
        return list(csv.DictReader(data.decode().splitlines()))
    optical, readings = read('optical'), read('readings')
    for i in range(51, 59):
        marks = [eye.Mark(float(r['frame_ms']), float(r['read_ms']),
                          float(r['gap_r']) if r['gap_r'] else None,
                          float(r['dx_r']) if r['dx_r'] else None, None)
                 for r in optical if int(r['id']) == i]
        lift = [(float(r['read_ms']), float(r['lift_mm'])) for r in readings if int(r['id']) == i]
        yield i, marks, lift


def simulated(detections, trace):
    held = []
    for d in detections:
        if d['gate']['verified']:
            origin = d['gate']['read']
            break
        if len(held) < 5:
            if d['ball'] and d['face']:
                held.append(d['ball'][2])
            else:
                held.clear()
    else:
        return [], []
    if len(held) < 5:
        return [], []
    scale = median(held)
    marks = []
    for d in detections:
        f, b, g = d['face'], d['ball'], d['gate']
        marks.append(eye.Mark(1000*(g['stamp']-origin), 1000*(g['read']-origin),
                        (f[1]-b[1])/scale if f and b else None,
                        (b[0]-f[0])/scale if f and b else None, -b[1]/scale if b else None))
    entries = [(1000*(x['obs']['now']-origin), x['encoder'])
               for x in trace if x['obs']['now'] >= origin-1.e-8]
    lift = [(t, sum(c*(v-base) for c, v, base in zip(LEVER, q, entries[0][1], strict=True)))
            for t, q in entries]
    return marks, lift


def studies(marks, lift, fixed=False):
    cases = dict(gap=eye.analyze(marks, lift, error=3.),
                 wide=eye.analyze(marks, lift, scales=(18., 20., 22.), error=5.),
                 gap3=eye.analyze(marks, lift, after=3, error=3.))
    if fixed:
        cases.update(fixed=eye.analyze(marks), fixed3=eye.analyze(marks, after=3))
    return cases


def grade(row):
    if len(row['contacts']) < 2:
        return None
    contact = row['contacts'][1]
    v, e = contact['outgoing'][2], row['level']
    return dict(speed=v, coefficient=e, extra=eye.extra(v, e), large=eye.extra(v, e) > 50,
                rise=contact['rise']*1000,
                next_ms=1000*(row['contacts'][2]['time']-contact['time']) if len(row['contacts']) > 2 else None)


def stream(prefix, pins):
    for group in range(4):
        path = ROOT.parent / f'{prefix}-{group}.json.gz'
        rows = json.loads(gzip.decompress(source(path, pins)))
        yield from rows


def simulate(prefix, pins):
    for row in stream(prefix, pins):
        marks, lift = simulated(row['detections'], row['trace'])
        cases = studies(marks, lift, True)
        yield dict(id=row['seed'], held=row['level'] is None, cases=cases, actual=grade(row))


def summary(rows, mode):
    paired = [(r['cases'][mode], r['actual']) for r in rows if not r['held']]
    scored = [(p, t) for p, t in paired if p['status'] == 'estimated' and t]
    calls = [bool(t and t['large']) for p, t in paired if p.get('above_50')]
    out = dict(releases=len(paired), held=sum(r['held'] for r in rows),
               held_estimates=sum(r['held'] and r['cases'][mode]['status'] == 'estimated' for r in rows),
               status=dict(Counter(p['status'] for p, t in paired)),
               actual=sum(t is not None for p, t in paired),
               actual_large=sum(bool(t and t['large']) for p, t in paired),
               correct=sum(calls), wrong=len(calls)-sum(calls),
               unsupported=sum(p['status']=='estimated' and not t for p, t in paired),
               scored=len(scored), included=sum(p['lower'] <= t['speed'] <= p['upper'] for p, t in scored),
               missed_high=sum(t['speed'] > p['upper'] for p, t in scored),
               median_width=median(1000*(p['upper']-p['lower']) for p, t in scored) if scored else None)
    for c in eye.CLOCKS:
        points = [(p['profiles'][c]['point'], t) for p, t in paired
                  if t and p.get('profiles', {}).get(c, {}).get('point')]
        errors = [1000*abs(f['speed']-t['speed']) for f, t in points]
        out[c] = dict(n=len(errors), mae=mean(errors) if errors else None)
    return out


def compute():
    pins = {}
    for path in (ROOT/'PROTOCOL.md', Path(eye.__file__), Path(__file__)):
        source(path, pins)
    if pins[str(ROOT/'PROTOCOL.md')] != PROTOCOL:
        raise ValueError('Protocol mismatch')
    real = [dict(id=i, cases=studies(m, z)) for i, m, z in desk(pins)]
    simulation = {name:list(simulate(prefix, pins)) for name, prefix in PANELS.items()}
    stats = {name:{mode:summary(rows, mode) for mode in rows[0]['cases']}
             for name, rows in simulation.items()}
    gates = {}
    for mode in ('gap', 'wide', 'fixed'):
        gates[mode] = all(s[mode]['wrong'] == s[mode]['held_estimates'] == 0 and
                          ('instant' not in name or 2*s[mode]['correct'] >= s[mode]['actual_large'] > 0)
                          for name, s in stats.items())
    gates['desk'] = gates['gap'] and gates['wide'] and sum(
        all(r['cases'][m].get('above_50') for m in ('gap', 'wide')) for r in real) >= 4
    return dict(pins=pins, desk=real, simulation=simulation, stats=stats, gates=gates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    args = p.parse_args()
    result = compute()
    data = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()
    path = ROOT/'results.json.gz'
    if args.record:
        with path.open('xb') as out:
            out.write(gzip.compress(data, mtime=0))
    elif gzip.decompress(path.read_bytes()) != data:
        raise ValueError('Replay differs')
    print(result['gates'])
    for r in result['desk']:
        print(r['id'], [(m, p['status'], round(p.get('extra_min', -1), 1)) for m, p in r['cases'].items()])
    for name, panel in result['stats'].items():
        for mode, s in panel.items():
            print(name, mode, s['correct'], s['wrong'], s['actual_large'],
                  s['included'], s['scored'], s['actual'], s['unsupported'], s['missed_high'],
                  s['stamp']['mae'], s['equal']['mae'])


if __name__ == '__main__':
    main()
