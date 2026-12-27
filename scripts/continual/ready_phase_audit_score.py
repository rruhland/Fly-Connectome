"""CL1836. Synthetic numeric exports and contrasts, never a motor or device interface."""
import argparse
from copy import deepcopy
import csv
import gzip
from hashlib import sha256
import json
from math import cos, radians, sin
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import ready_phase_audit as audit


ROOT = Path('artifacts/cl1836_ready_phase_audit')
SOURCE = ROOT.parent/'cl1830_packet_access'/'results.json.gz'
SPAN = ROOT.parent/'cl1835_descent_span'
VERSION = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91'
FILES = ('bouncing/ready.py', 'bouncing/sandbox_stream.py', 'bouncing/desk.py', 'bouncing/attempt.py', 'bouncing/practice.py',
         'bouncing/ready_views.py', 'continual/bounce_desk.py', 'continual/bounce_rebound8.py',
         'continual/bounce_measured.py', 'continual/bounce_reacquire7.py', 'continual/bounce_stroke8.py')
ZIP = ROOT/'ready-phase-audit.zip'
DATA = ROOT/'results.json.gz'


def source(name, pins):
    ref = VERSION+':'+name
    data = subprocess.check_output(['git', 'show', ref])
    pins[ref] = sha256(data).hexdigest()
    return data.decode()


def read(path, pins):
    blob = path.read_bytes()
    pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(blob).hexdigest()
    if path.suffix == '.gz':
        return json.loads(gzip.decompress(blob))
    if path.suffix == '.json':
        return json.loads(blob)


def held_radius(frames):
    """Rebuild the simulated scale from the first five co-visible detections."""
    radii = []
    for x in frames:
        b, f, w = x['ball'], x['face'], x['wrist']
        if (b and f and w and w['ball'] and x['gate']['read']-w['stamp'] <= .068
                and abs(b[0]-f[0]) < .75*f[2]):
            radii.append(b[2])
            if len(radii) == 5:
                return median(radii)
        else:
            radii.clear()
    raise ValueError('No held reference')


def real(pins):
    """The public extracts allow only a face-relative diagnostic."""
    def data(name):
        text = source('artifacts/real_bouncing/desk65/'+name+'.csv', pins)
        return list(csv.DictReader(text.splitlines()))
    optical, reads = data('optical'), data('readings')
    rows = []
    for trial in range(51, 59):
        frames = [f for f in optical if int(f['id']) == trial]
        polls = [r for r in reads if int(r['id']) == trial]

        def get(i, k='frame_ms'):
            return float(frames[i][k])

        large = [i for i, q in enumerate(frames) if 0 <= get(i, 'read_ms') < 150
                 and float(q['ball_radius_ratio'] or 0) >= 1.45]
        if not large:
            rows.append(dict(id=trial, count=0))
            continue
        assert all(frames[k]['point'] == '1' and frames[k]['retained'] == '0' for k in large)
        a, b = large[0]-1, large[-1]+1
        assert large == list(range(a+1, b))
        now = get(b, 'read_ms')
        k = next(k for k, r in enumerate(polls) if float(r['read_ms']) == now)
        prev = float(polls[k-1]['read_ms'])
        flags = all(frames[j][key] == '1' for j in (b, b+1) for key in ('point', 'face', 'wrist'))
        rows.append(dict(id=trial, count=len(large), flags=flags, read_ms=now, stamp_ms=get(b),
                         prior_age_ms=prev-get(a), age_ms=now-get(a), span_ms=get(b)-get(a),
                         earliest_wrist_after_anchor_read_ms=get(b)-65-get(a, 'read_ms'),
                         wrist_age_upper_ms=now-get(b)+65, wrote=bool(int(polls[k]['wrote'])),
                         approach_flag=bool(int(frames[a]['approach'])),
                         gaps=[get(j, 'gap_r') for j in (a, b-1, b, b+1)],
                         next_read_ms=get(b+1, 'read_ms')))
    return rows


def desk_record(blade, start, polls):
    return dict(version=3, synthetic=True, summary=dict(demo=False), center=[0., 0., 0.],
                survey=dict(profile='desk1', blade=blade), active=start, samples=[], marks=[],
                onset=dict(wrist=[]), table_processing=[], exchanges=[dict(sampled=t) for t in polls],
                wrist_relay=dict(profile='react1', holds=[], uses=[], resumed=[]))


def position(d, i, radius):
    b = d['marks'][i][1]
    h = (d['survey']['blade'][1]-b[1])*.020/radius-.026
    return [0., 0., h]


def insert(d, t, readout, face, ball, wrist, wt, radius):
    d['marks'].append([face, ball, wrist])
    d['samples'].append(dict(stamp=t, sampled=readout,
                             point=position(d, -1, radius) if ball else None))
    # Availability is synthesized at stamp time. No physical transport assumed.
    d['table_processing'].append([t, t, True])
    d['onset']['wrist'].append([wt, wt] if wrist else None)


def example():
    polls = [10.+i/30 for i in range(7)]
    d = desk_record([320., 350., 80.], polls[0], polls)
    for i, gap in enumerate([11., 9., 6.6, 3.2, 2.4, 3.7, 4.4]):
        t = polls[i]-.020
        insert(d, t, polls[i], [320., 350.],
               [320., 350.-gap*20., 30. if i in (2, 3) else 20.],
               [250., [130, 160, 202, 256, 293, 270, 255][i], 20.], t+.004, 20.)
    return d


def export(episode, original):
    # Adopt the already established CL1830 simulator scale. Check every available ratio.
    det = episode['detections']
    marks = original['rows']
    times = [100.+t['obs']['now'] for t in episode['trace']]
    held = [x['face'] for x in det if x['face'] and x['gate']['read'] < 0][:5]
    blade = list(map(median, zip(*held)))
    start = original['start']
    record = desk_record(blade, 100.+start if start is not None else None, times)
    radius = held_radius(det)
    for o, m in zip(det, marks, strict=True):
        assert m['t'] == o['gate']['stamp'] and m['read'] == o['gate']['read']
        if m['ratio']:
            assert abs(o['ball'][2]/radius-m['ratio']) < 1.e-10
        w = o['wrist']
        insert(record, 100.+m['t'], 100.+m['read'], o['face'] and o['face'][:2],
               deepcopy(o['ball']), w and w['ball'], w and 100.+w['stamp'], radius)
    return record, radius


def drop_mark(d, index):
    for items in (d['samples'], d['marks'], d['onset']['wrist'], d['table_processing']):
        del items[index]


def altered(d, radius, first, mode):
    d = deepcopy(d)
    m, times = d['marks'], d['onset']['wrist']
    if mode == 'absent':
        m[first+1][2] = times[first+1] = None
    elif mode == 'reuse':
        if times[first] is None:
            return None
        t = d['samples'][first+1]['stamp']
        if t-times[first][0] >= .065:
            return None
        m[first+1][2], times[first+1] = m[first][2], times[first]
    elif mode == 'slower':
        for k in reversed(range(first+1, len(m), 2)):
            drop_mark(d, k)
    elif mode == 'held':
        d['wrist_relay']['holds'].append(d['samples'][first]['sampled'])
    elif mode == 'tilt':
        x, y, _ = d['survey']['blade']
        c, s = cos(radians(8)), sin(radians(8))
        for i, (face, ball, _) in enumerate(m):
            for p in (face, ball):
                if p:
                    u, v = p[0]-x, p[1]-y
                    p[0], p[1] = x+c*u-s*v, y+s*u+c*v
            if ball:
                d['samples'][i]['point'] = position(d, i, radius)
    else:
        which, axis, direction = mode
        for i in ([first, first+1] if which == 2 else [first+which]):
            if not m[i][1]:
                return None
            m[i][1][axis] += radius*direction
            d['samples'][i]['point'] = position(d, i, radius)
    return d


def challenge(d, radius, index):
    variants = {}
    for key in ('absent', 'reuse', 'slower', 'tilt', 'held'):
        alt = altered(d, radius, index, key)
        variants[key] = None if alt is None else audit.review(alt)['events'][0]
    substitutions = []
    for which in (0, 1, 2):
        for axis in (0, 1):
            for sign in (-1, 1):
                alt = altered(d, radius, index, (which, axis, sign))
                if alt is None:
                    continue
                e = audit.review(alt)['events'][0]
                substitutions.append(dict(which=which, axis=axis, sign=sign, side=e['side_rise'],
                                          supported=e['supported']))
    return dict(variants=variants, substitutions=substitutions)


def timing(row, now, first, cost):
    # Ground truth is used only here, after all observations have been scored.
    hit = row['contacts'][0]
    records = cost['receipts'][0]

    def which(i):
        stamp = row['detections'][i]['gate']['stamp']
        x, = [v for v in records if v[0] == stamp]
        _, _, lower, upper = x
        assert lower <= upper <= stamp
        return 'before' if upper < hit['time'] else 'after' if lower > hit['time'] else 'across'
    assert now == row['detections'][first]['gate']['read']
    return dict(exposure=which(first),
                after_rough_apex_ms=1000*(now-hit['time']-hit['outgoing'][2]/9.81),
                remaining_ms=1000*(row['contacts'][1]['time']-now) if len(row['contacts']) >= 2 else None)


def film(path, old, pins):
    row, = read(path, pins)
    assert row['seed'] == old['seed']
    d, radius = export(row, old)
    out = dict(seed=row['seed'])
    if old['start'] is None:
        try:
            audit.review(d)
        except audit.Unsupported as e:
            assert str(e) == 'No recorded activation'
            return dict(out, inactive=True)
        raise AssertionError("Non-activated recording accepted")
    original = audit.review(d)
    out['original'] = original
    if not original['events']:
        return out
    e, = original['events']
    offset = next(i for i, x in enumerate(d['samples']) if x['sampled'] == d['active'])
    j = offset+e['index']
    assert e['count'] == 1 and d['marks'][j+1][1]
    d['marks'][j+1][1][2] = 1.55*radius
    extended, = audit.review(d)['events']
    assert extended['count'] == 2
    results = dict(out, double=extended, **challenge(d, radius, j+2))
    cost = read(path.with_name('cost-'+path.name[:-3]), pins)
    results['timing'] = [timing(row, row['detections'][k]['gate']['read'], k, cost)
                         for k in (j+2, j+3, j+4)]
    return results


def audit_span(pins):
    rows = read(SPAN/'results.json.gz', pins)['rows']
    truth = read(SPAN/'exposures.json.gz', pins)['rows']
    results = []
    for r in rows:
        event = r.get('event')
        if not event:
            continue
        i = r['i']
        f = SPAN/r['panel']/str(i//24)/f'active-{i%24}.json.gz'
        tape, = read(f, pins)
        assert tape['seed'] == r['seed']
        d = tape['detections']
        k = next(i for i, x in enumerate(d) if x['gate']['stamp'] == event['time'])
        earlier = next(i for i, x in enumerate(d) if x['gate']['stamp'] == event['anchor'])
        # Look at the two most recent distinct wrist exposures on the original tape.
        def image(x):
            w = x['wrist']
            return audit.Mark(x['gate']['stamp'], x['gate']['read'], True, x['face'], x['ball'],
                              w and w['ball'], w and w['stamp'], False, True, None)
        a, b = map(image, d[k-1:k+1])
        new_pair = a.wt > max(x['wrist']['stamp'] for x in d[:k-1] if x['wrist'] and x['wrist']['ball'])
        # Compare only the final pair here. Record reuse across the earlier boundary separately.
        rate, problem = audit.wrist(a, b)
        assert problem is None and rate is not None
        assert earlier == k-3
        # The reported secant is reproducible from the stored registered centers.
        scale = held_radius(d)
        assert abs(audit.velocity(image(d[earlier]), b, scale)-event['velocity']) < 1.e-8
        assert abs(audit.velocity(a, b, scale)-event['contrast']) < 1.e-8
        info = next(x for x in truth if x['seed'] == r['seed'])
        results.append(dict(seed=tape['seed'], estimated=event['velocity'], adjacent=event['contrast'],
                            age=event['read']-event['anchor'], wrist=rate, both_new=new_pair, exposure=info['kind']))
    assert len(results) == 16
    return results


def summarise(rows):
    extended = [r for r in rows if 'double' in r]
    def totals(seq):
        ok = [e for e in seq if e]
        return dict(n=len(ok), side=sum(e['side_rise'] for e in ok), paired=sum(e['supported'] for e in ok),
                    approach=sum(e['supported'] and e['approach'] for e in ok),
                    conflict=sum(e['opposed'] for e in ok))
    groups = dict(single=totals([r['original']['events'][0] for r in extended]),
                  double=totals([r['double'] for r in extended]))
    groups.update({k:totals([r['variants'][k] for r in extended]) for k in extended[0]['variants']})
    for which, key in enumerate(('first', 'next', 'both')):
        items = [s for r in extended for s in r['substitutions'] if s['which'] == which]
        groups[key] = dict(n=len(items), side=sum(i['side'] for i in items),
                           paired=sum(i['supported'] for i in items))
    for key, index in (('double', 1), ('slower', 2)):
        accepted = [r for r in extended
                    if (r[key] if key == 'double' else r['variants'][key])['supported']]
        marks = [r['timing'][index] for r in accepted]
        remaining = [t['remaining_ms'] for t in marks if t['remaining_ms'] is not None]
        groups[key].update(low_after=sum(r['timing'][0]['exposure']=='after' for r in accepted),
                           confirmed_after=sum(t['exposure']=='after' for t in marks),
                           past_apex=sum(t['after_rough_apex_ms']>=0 for t in marks),
                           remaining=len(remaining), remaining_ms=median(remaining))
    return groups


def run():
    pins = {}
    for f in FILES:
        source('scripts/'+f, pins)
    for f in (ROOT/'PROTOCOL.md', ROOT/'TIMING.md', Path(__file__), Path(audit.__file__)):
        read(f, pins)
    original = read(SOURCE, pins)
    rows = []
    for panel in ('1813', '1824'):
        for i, r in enumerate(original['groups'][panel]):
            file = (ROOT.parent/'cl1813_repeat_land'/str(i//24)/f'active-{i%24}.json.gz' if panel == '1813'
                    else ROOT.parent/'cl1824_time_play'/'landing'/f'active-{i}.json.gz')
            rows.append(film(file, r, pins))
    holds = []
    for i in range(24, 28):
        h, = read(ROOT.parent/'cl1813_repeat_land'/'2'/f'select-{i}.json.gz', pins)
        assert not any(t['started'] for t in h['trace'])
        try:
            polls = [t['obs']['now']+100. for t in h['trace']]
            centers = [x['face'] for x in h['detections'] if x['face']][:5]
            blade = list(map(median, zip(*centers)))
            d = desk_record(blade, None, polls)
            for x in h['detections']:
                w, f, a = x['wrist'], x['face'], x['gate']
                insert(d, 100.+a['stamp'], 100.+a['read'], f and f[:2], x['ball'],
                       w and w['ball'], w and 100.+w['stamp'], .26*blade[2])
            audit.review(d)
        except audit.Unsupported as e:
            assert str(e) == 'No recorded activation'
            holds.append(h['seed'])
    assert len(holds) == 4
    return dict(real=real(pins), span=audit_span(pins), rows=rows, holds=holds,
                stats=summarise(rows), pins=pins)


def examples():
    original = example()
    return [original, altered(original, 20., 4, 'reuse'), altered(original, 20., 4, 'held')]


def bundle(record):
    src = Path(audit.__file__)
    contents = {src.name:src.read_bytes(), 'START.md':(ROOT/'START.md').read_bytes()}
    for k, d in enumerate(examples(), 1):
        contents[f'examples/{k:03}.json'] = (json.dumps(d, allow_nan=False, indent=2)+'\n').encode()
    if record:
        with ZipFile(ZIP, 'x') as zipfile:
            for filename, raw in contents.items():
                entry = ZipInfo(filename)
                entry.external_attr = 0o100644 << 16
                zipfile.writestr(entry, raw, compress_type=ZIP_DEFLATED)
    with ZipFile(ZIP) as zipfile, TemporaryDirectory() as tmp:
        assert list(contents) == zipfile.namelist()
        for filename, raw in contents.items():
            assert raw == zipfile.read(filename)
            file = Path(tmp)/filename
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(raw)
        cmd = [sys.executable, '-I', '-B', src.name, 'examples']
        parsed = json.loads(subprocess.check_output(cmd+['--json'], cwd=tmp))
        assert parsed == audit.inspect(Path(tmp)/'examples')
        assert parsed['supported'] == 1 and parsed['runs'] == 3 and parsed['skipped'] == 0
        print(subprocess.check_output(cmd, cwd=tmp, text=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--bundle', action='store_true')
    args = parser.parse_args()
    if args.bundle:
        bundle(args.record)
        return
    start = process_time()
    result = run()
    blob = json.dumps(result, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    if args.record:
        with DATA.open('xb') as out:
            out.write(gzip.compress(blob, mtime=0))
    else:
        assert gzip.decompress(DATA.read_bytes()) == blob
    print(result['stats'], process_time()-start)


if __name__ == '__main__':
    main()
