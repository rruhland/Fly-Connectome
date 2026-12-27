"""CL1845. Replay the public CL1836 reader and challenge its position evidence."""
import argparse
from copy import deepcopy
import csv
from dataclasses import replace
import gzip
from itertools import product
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import mean, median
from time import process_time

from . import camera_identity as check, camera_identity_log as local
from . import ready_phase_audit as reader, ready_phase_audit_score as archive


ROOT = Path('artifacts/cl1845_camera_identity')
RESULT = ROOT / 'results.json.gz'
DIRECTIONS = tuple(product((0, 1), (-1, 1)))
REPORTS = ('prior', 'side', 'fixed', 'learned', 'simultaneous', 'exchanged', 'earlier', 'later')


def shift(frames, slots, axis, sign):
    # Match CL1836 pixel cardinal directions. Positive image y decreases gap.
    moved = list(frames)
    for i in slots:
        f = moved[i]
        moved[i] = replace(f, x=f.x+sign if axis == 0 else f.x, gap=f.gap-sign if axis == 1 else f.gap)
    return moved


def evaluation(frames, flag, swap=None):
    values = check.measure(frames, swap=swap)
    for mode, kwargs in (('earlier', dict(offset=-.010)), ('later', dict(offset=.010)),
                         ('simultaneous', dict(simultaneous=True))):
        values[mode] = check.measure(frames, **kwargs)['learned']
    indicators = {mode: bool(flag and check.consistent(values, mode)) for mode in REPORTS[1:]}
    indicators['prior'] = flag
    return dict(error=values, flags=indicators)


def challenge(frames, slots, labels=None, swap=None):
    rows = []
    for i, (axis, sign) in enumerate(DIRECTIONS):
        alt = shift(frames, slots, axis, sign)
        rows.append(evaluation(alt, labels[i] if labels is not None else True, swap))
    return rows


def real(pins):
    """Record sides only. Physical center quality, identity and wrist timing are unknown."""
    text = archive.source('artifacts/real_bouncing/desk65/optical.csv', pins)
    optical = list(csv.DictReader(text.splitlines()))
    seen = {}
    for trial in range(51, 59):
        frames = [x for x in optical if int(x['id']) == trial and float(x['read_ms']) >= 0]
        enlarged = [i for i, x in enumerate(frames) if float(x['read_ms']) < 150
                    and float(x['ball_radius_ratio'] or 0.) >= 1.45]
        key = str(trial)
        if not enlarged:
            seen[key] = None
            continue
        end = enlarged[-1]
        assert end >= 1 and enlarged == list(range(enlarged[0], end+1))

        def frame(r):
            if not (r['face'] == r['point'] == '1' and r['dx_r'] and r['gap_r']):
                return None
            return check.Frame(float(r['frame_ms']) / 1000, float(r['read_ms']) / 1000,
                               float(r['dx_r']), float(r['gap_r']))

        raw = frames[end-1:end+3]
        marks = [frame(r) for r in raw]
        assert len(marks) == 4 and all(marks)
        result = check.measure(marks)
        shifts = [challenge(marks, slots) for slots in ((2,), (3,), (2, 3), (1,))]
        target = frame(frames[end+3])
        seen[key] = dict(
            large=len(enlarged), read=marks[-1].read, wrist_flags=sum(r['wrist'] == '1' for r in raw),
            intersection=check.meeting(marks), side=check.consistent(result, 'side'),
            x=result['horizontal'], z=result['side'],
            accepted_shifts=[[q['flags']['side'] for q in group] for group in shifts],
            **future(*marks[-2:], target))
    assert len([x for x in seen.values() if x]) == 7
    return seen


def future(c, d, target):
    if target is None or not d.read < target.read or not .015 <= target.t-d.t <= .085:
        return dict(next_error=None)
    return dict(next_error=check.height(c, d, target.t) - target.gap,
                next_stamp_ms=1000*(target.t-d.t), next_read_ms=1000*(target.read-d.read))


def rotate(d, which, angle, scale):
    """Rotate detector centers rigidly about survey face or image center, preserving stamps."""
    data = deepcopy(d)
    c, s = cos(radians(angle)), sin(radians(angle))
    x, y = data['survey']['blade'][:2] if which == 'side' else (320., 240.)
    for i, marks in enumerate(data['marks']):
        for p in (marks[:2] if which == 'side' else marks[2:]):
            if p:
                u, v = p[0]-x, p[1]-y
                p[0], p[1] = x+c*u-s*v, y+s*u+c*v
        if which == 'side' and marks[1]:
            data['samples'][i]['point'] = archive.position(data, i, scale)
    return data


def window(d, count):
    ao, = reader.review(d)['events']
    assert ao['count'] == count
    stop = ao['index'] + count + 2
    frames, _ = reader.parse(d)
    marks = [local.observed(o, frames[stop-1].radius) for o in frames[stop-4:stop]]
    assert len(marks) == 4 and all(marks)
    return marks, ao['supported'], stop


def extract(panel, index, original, earlier, pins):
    path = (ROOT.parent / 'cl1813_repeat_land' / str(index//24) / f'active-{index%24}.json.gz'
            if panel == '1813' else ROOT.parent / 'cl1824_time_play' / 'landing' / f'active-{index}.json.gz')
    episode, = archive.read(path, pins)
    assert pins[str(path)] == earlier['pins'][str(path)]
    assert episode['seed'] == original['seed']
    record, radius = archive.export(episode, original)
    if record['active'] is None:
        return None
    original_run = reader.review(record)['events']
    if not original_run:
        return None
    single, supported, stop = window(record, 1)
    offset = next(i for i, s in enumerate(record['samples']) if s['sampled'] == record['active'])
    # Last incoming mark for the two-frame stress was the first following mark beforehand.
    first = offset + stop - 1
    record['marks'][first-1][1][2] = 1.55 * radius
    marks, flag, stop = window(record, 2)
    assert first == offset + stop - 2

    def indications(which):
        result = []
        for axis, sign in DIRECTIONS:
            variant = archive.altered(record, radius, first, (which, axis, sign))
            perturbed, support, _ = window(variant, 2)
            slots = ((2,), (3,), (2, 3))[which]
            expected = shift(marks, slots, axis, sign)
            assert all(abs(x.x-y.x) + abs(x.gap-y.gap) < 1.e-8 for x, y in zip(expected, perturbed))
            result.append(support)
        return result

    # CL1836 support can change if a shifted center changes side direction.
    trials = [indications(which) for which in range(3)]
    rotations = {}
    for camera, angle in product(('side', 'wrist'), (-8, 8)):
        altered = rotate(record, camera, angle, radius)
        rotated, support, _ = window(altered, 2)
        rotations[camera+str(angle)] = evaluation(rotated, support)

    frames, _ = reader.parse(record)
    portable, = local.inspect(record)['events']
    assert portable['prior_rise'] == flag
    assert portable['wrist_vertical'] == check.measure(marks)['learned']
    return dict(portable=portable, panel=panel, index=index, seed=episode['seed'],
                marks=marks, flag=flag, rotations=rotations,
                single=evaluation(single, supported), trials=trials, target=local.observed(frames[stop], radius))


def shifted_trials(item, donor):
    marks = item['marks']
    labels = item['trials']
    row = {key: item[key] for key in ('panel', 'index', 'seed', 'single', 'rotations', 'portable')}
    swap = None if donor is None else donor['slope']
    row.update(pair=evaluation(marks, item['flag'], swap), donor=donor, read=marks[-1].read)
    if row['pair']['flags']['learned']:
        timing = row['portable']['timing']
        errors = row['pair']['error']
        for k, direction in (('earlier', -1), ('later', 1)):
            assert abs(errors[k] - errors['learned'] - direction * 10 * timing['radii_per_ms']) < 1.e-8
    for i, (key, slots) in enumerate(zip(('first', 'following', 'both'), ((2,), (3,), (2, 3)))):
        row[key] = challenge(marks, slots, labels[i], swap)
    # CL1836 support does not depend on the final enlarged center, just size and point availability.
    row['anchor'] = challenge(marks, (1,), [item['flag']]*4, swap)
    return row


def panel(pins, original, earlier, name):
    items = [item for i, o in enumerate(original['groups'][name])
             if (item := extract(name, i, o, earlier, pins))]
    donors = []
    for item in items:
        slope = check.measure(item['marks'])['slope']
        if slope is not None:
            donors.append(dict(seed=item['seed'], slope=slope))
    assert len(donors) >= 2
    swapped = {x['seed']: donors[i-1] for i, x in enumerate(donors)}
    return [shifted_trials(item, swapped.get(item['seed'])) for item in items], items


def grade(rows, items, earlier):
    """Only the grader reads the next mark or simulated contact times."""
    old = {r['seed']: r for r in earlier['rows'] if 'double' in r}
    assert list(old) == [r['seed'] for r in rows]
    for r, item in zip(rows, items, strict=True):
        reference = old[r['seed']]
        assert r['pair']['flags']['prior'] == reference['double']['supported']
        assert [v['flags']['prior'] for k in ('first', 'following', 'both') for v in r[k]] == [
            v['supported'] for v in reference['substitutions']]
        now = reference['double']['following']['read_ms']
        assert abs(now - 1000 * r['read']) < 1.e-4
        r['first_exposure'] = reference['timing'][0]['exposure']
        r['times'] = reference['timing'][1]
        r.update(future(*item['marks'][-2:], item['target']))


def summarize(rows):
    matched = [r for r in rows if r['pair']['flags']['prior']
               and all(r['pair']['error'][k] is not None for k in REPORTS[1:])]
    helpers = {}
    for key in REPORTS:
        originals = [r for r in rows if r['pair']['flags'][key]]
        valid = [r for r in originals if r['next_error'] is not None]
        times = [r['times']['remaining_ms'] for r in originals if r['times']['remaining_ms'] is not None]
        shifts = {k: sum(t['flags'][key] for r in rows for t in r[k])
                  for k in ('first', 'following', 'both', 'anchor')}
        single = None if key == 'exchanged' else sum(r['single']['flags'][key] for r in rows)
        current = dict(n=len(originals), single=single,
                       support_by_panel=[sum(r['panel']==p for r in originals) for p in ('1813', '1824')],
                       first_attempts=sum(r['panel'] == '1824' or r['index'] % 6 == 0 for r in originals),
                       straddled=sum(r['first_exposure'] == 'across' for r in originals),
                       late=sum(r['times']['after_rough_apex_ms'] >= 0 for r in originals),
                       lead100=sum(t >= 100 for t in times), remaining=len(times),
                       median_ms=median(times) if times else None, shifts=shifts,
                       targets=len(valid), forecast_mae=mean(abs(r['next_error']) for r in valid) if valid else None)
        if key != 'prior':
            residuals = [r['pair']['error'] for r in matched]
            gains = [abs(e[key]) - abs(e['learned']) for e in residuals]
            current.update(matched=len(residuals), vertical_mae=mean(abs(e[key]) for e in residuals) if gains else None,
                           without_best=(sum(gains)-max(gains))/(len(gains)-1) if len(gains)>1 else None)
        helpers[key] = current
    rotations = {k: {mode: sum(r['rotations'][k]['flags'][mode] for r in rows)
                     for mode in ('prior', 'side', 'learned')} for k in rows[0]['rotations']}
    return dict(modes=helpers, rotations=rotations)


def timing(rows, desk):
    def side(items, x, z):
        meets = [v['intersection'] for v in items if v['intersection']]
        valid = [v for v in items if v[z] is not None]
        return dict(n=len(items), crossings=len(valid), positive=sum(v[z] > 0 for v in valid),
                    signed_median=median(v[z] for v in valid),
                    abs_horizontal=median(abs(v[x]) for v in valid),
                    intersections=len(meets), observed_gap=median(q['gap'] for q in meets),
                    between=sum(q['between'] for q in meets))

    real_windows = [r for r in desk.values() if r]
    simulated = [r['portable'] for r in rows]
    earlier = [r for r in simulated if r['prior_rise']]
    margins = [r['timing']['margin_ms'] for r in earlier if r['timing']]
    return dict(desk=side(real_windows, 'x', 'z'),
                all_simulated=side(simulated, 'side_x', 'side_vertical'),
                prior_simulated=side(earlier, 'side_x', 'side_vertical'),
                margin_ms=[min(margins), median(margins), max(margins)])


def run():
    pins = {}
    for f in (ROOT/'PROTOCOL.md', ROOT/'TIMING.md', Path(__file__), Path(local.__file__),
              Path(reader.__file__), Path(archive.__file__), Path(check.__file__)):
        archive.read(f, pins)
    earlier = archive.read(archive.DATA, pins)
    original = archive.read(archive.SOURCE, pins)
    for depended in (archive.SOURCE, Path(reader.__file__), Path(archive.__file__)):
        name = str(depended.resolve().relative_to(Path.cwd()))
        assert earlier['pins'][name] == pins[name]
    rows, items = [], []
    for name in ('1813', '1824'):
        group, source = panel(pins, original, earlier, name)
        rows.extend(group)
        items.extend(source)
    grade(rows, items, earlier)
    stats = summarize(rows)
    baseline = stats['modes']['prior']
    assert baseline['n'] == 13 and baseline['single'] == 4 and baseline['shifts']['both'] == 44
    desk = real(pins)
    return dict(rows=rows, stats=stats, real=desk, timing=timing(rows, desk), pins=pins)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    args = p.parse_args()
    start = process_time()
    result = run()
    blob = json.dumps(result, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    if args.record:
        with RESULT.open('xb') as handle:
            handle.write(gzip.compress(blob, mtime=0))
    else:
        assert blob == gzip.decompress(RESULT.read_bytes())
    print(json.dumps(result['stats'], indent=2))
    print(json.dumps(result['timing'], indent=2))
    print('CPU seconds', process_time()-start)


if __name__ == '__main__':
    main()
