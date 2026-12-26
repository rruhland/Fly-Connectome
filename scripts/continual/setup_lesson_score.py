"""CL1514. Fixed-history replay of timing calibration, without simulator imports."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import time

from . import gap_bridge as bridge, setup_lesson as lesson


ROOT = Path('artifacts/cl1514_setup_lesson')
ARCHIVE = ROOT.parent/'cl1442_renew_motion'
OUT = ROOT/'results.json.gz'
MODES = tuple(lesson.alternatives([], [], 'rise'))


def offset(skew, y):
    # All visible simulated gaps are within (0, 16). No later mark can be
    # moved to an earlier read. Only stamp intervals and apparent age change.
    return skew*((y if y is not None else 8.) - (16. if skew > 0 else 0.))


def replay(history, skew=0.):
    state, rows = [], []
    for i, (key, marks) in enumerate(history.items()):
        path = [(r*.001, t+offset(skew, y), y) for r, t, y in marks]
        rows_by_phase, new = lesson.record(path, state)
        state.extend(new)
        rows.append(dict(id=key, order=i, frames=len(path), **rows_by_phase))
    return dict(rows=rows, model=vars(lesson.fit(state)), skew=skew)


def grade(room, impacts=None):
    for record in room['rows']:
        row = record.get('rise')
        if not row:
            continue
        read = row['source'][-1][0]
        if 'low' in row:
            actual = row['low'][1]
            row.update(lead_low_ms=1000*(actual-read),
                       low_error={k:1000*(v-actual) for k,v in row['predicted'].items() if v is not None})
        if impacts and record['id'] in impacts:
            hit = impacts[record['id']]
            lag = offset(room['skew'], row['level'])
            row.update(collision=hit, lead_hit_ms=1000*(hit-read),
                       hit_error={k:1000*(v-lag-.04-hit) for k,v in row['predicted'].items() if v is not None})


def summarize(drops, phase, field):
    selected = [d for d in drops if phase in d and field in d[phase] and len(d[phase][field]) == len(MODES)]
    tolerance = .5 if field == 'error' else 33.

    def stats(seq):
        out = {}
        for k in MODES:
            err = [r[phase][field][k] for r in seq]
            gain = [abs(e)-abs(r[phase][field]['signed']) for e,r in zip(err, seq)]
            if not err:
                continue
            out[k] = dict(mae=mean(map(abs, err)), bias=mean(err), worst=max(map(abs,err)),
                          within=sum(abs(e) <= tolerance for e in err),
                          omitted=sum(gain)-max(gain), better=sum(d > 1e-9 for d in gain),
                          worse=sum(d < -1e-9 for d in gain),
                          saved=sum(abs(e) > tolerance >= abs(r[phase][field]['signed']) for e,r in zip(err,seq)),
                          displaced=sum(abs(e) <= tolerance < abs(r[phase][field]['signed']) for e,r in zip(err,seq)))
        return out
    def lead(row):
        if field == 'error':
            return 1000*(row['target'][1]-row['source'][-1][0])
        return row['lead_low_ms' if field == 'low_error' else 'lead_hit_ms']
    leads = [lead(d[phase]) for d in selected]
    first = [r for r in selected if r['order'] == 0]
    later = [r for r in selected if r['order'] > 0]
    return dict(n=len(selected), n_first=len(first), n_later=len(later), all=stats(selected),
                lead_ms=median(leads) if leads else None, late=sum(t <= 0 for t in leads),
                first=stats(first), later=stats(later))


def stats(rooms):
    rows = [item for room in rooms for item in room['rows']]
    by_phase = {}
    for phase in ('fall', 'rise'):
        events = [r[phase] for r in rows if phase in r]
        by_phase[phase] = dict(issued=len(events), rejected=sum(
            'lesson' in e and not e['lesson']['usable'] for e in events),
            fallbacks=sum(len(e['fallback']) for e in events),
            **summarize(rows, phase, 'error'))
    return dict(offers=len(rows), no_activation=sum(not d['frames'] for d in rows),
                skew_ms=[1000*r['model']['skew'] for r in rooms],
                **by_phase, low=summarize(rows,'rise','low_error'), hit=summarize(rows,'rise','hit_error'))


def read(path, pins):
    raw = path.read_bytes()
    pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(raw).hexdigest()
    return raw


def run():
    pins = {}
    for path in (ROOT/'PROTOCOL.md', Path(__file__), Path(lesson.__file__),
                 Path(bridge.__file__), Path(bridge.lens.__file__)):
        read(path, pins)
    raw = subprocess.check_output(['git','show',bridge.lens.DESK])
    pins[bridge.lens.DESK] = sha256(raw).hexdigest()
    desk = replay(bridge.desk(raw))
    grade(desk)
    rooms = dict(desk=[desk])
    for panel in ('cl1420', 'cl1434'):
        for g in range(4):
            path = ARCHIVE/panel/'vision'/'local'/f'part-{g}.json.gz'
            data = json.loads(gzip.decompress(read(path, pins)))
            history, impacts = {}, {}
            for row in data:
                history[row['seed']] = bridge.simulated(row)
                if history[row['seed']] and len(row['contacts']) >= 2:
                    origin = next(d['gate']['read'] for d in row['detections'] if d['gate']['verified'])
                    impacts[row['seed']] = row['contacts'][1]['time']-origin
            if len(history) != 9:
                raise ValueError('Expected eight releases and one hold')
            for shift in (0, 2, -2):
                simulated = replay(history, shift*.001)
                grade(simulated, impacts)
                rooms.setdefault(f'{panel}_{shift}', []).append(simulated)
    return dict(pins=pins, rooms=rooms, stats={k:stats(v) for k,v in rooms.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    start = time.process_time()
    result = run()
    code = json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()+b'\n'
    if args.record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(code, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != code:
        raise ValueError('Replay mismatch')
    for k, s in result['stats'].items():
        print(k, 'skew', [round(x, 2) for x in s['skew_ms']])
        for label in ('fall', 'rise', 'low', 'hit'):
            row = s[label]
            if row['later']:
                print(label, row['n'], row['n_later'], ' '.join(f"{m}={v['mae']:.3f}" for m, v in row['later'].items()))
    print('CPU', round(time.process_time()-start, 4))


if __name__ == '__main__':
    main()
