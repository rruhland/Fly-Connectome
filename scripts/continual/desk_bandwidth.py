"""CL1473. Compare logged table play and Desk 65. No simulator or motor imports."""
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl1473_desk_bandwidth')
DESK = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
TABLE = {'CL909': Path('artifacts/cl909_intercept_games/carry/live-3.json.gz'),
         'CL1426': Path('artifacts/cl1426_pitch_interruption/carry/live-0.json.gz'),
         'CL651': Path('artifacts/cl651_fresh_motion/carry/live-3.json.gz')}
AXES = ('pan', 'shoulder', 'elbow', 'wrist', 'roll')
PITCH = AXES[1:4]
CAP = np.degrees(.8*5.2/60)
DELAYS = (0, 1, 2, 4)
EPS = 1e-7


def stats(values):
    x = [v for v in values if v is not None]
    if not x:
        return dict(n=0)
    lo, med, p95, hi = np.percentile(x, [0, 50, 95, 100], axis=0)
    return dict(n=len(x), minimum=lo, median=med, p95=p95, maximum=hi)


def response(t, issued, q):
    """Desk 65 first sustained response. t in ms, issued[i] follows q[i]."""
    idx = np.flatnonzero(abs(issued) >= .25)
    if not len(idx):
        return None
    i = idx[0]
    sign = np.sign(issued[i])
    for j in range(i+1, len(t)-1):
        if max(np.diff(t[j-1:j+2])) > 55 or min(sign*issued[j-1:j+1]) <= 0:
            break
        if min(sign*(q[j:j+2]-q[i])) >= .25:
            return t[j]-t[i]
    return None


def motion(t, q, ref, step):
    """Read-aligned movement. ref[i] is the target before the new selection."""
    if len(t) != len(q) or len(t) <= 3*step or q.shape != ref.shape or min(np.diff(t)) <= 0:
        raise ValueError('Unaligned clock')
    result = {}
    for key, x in [('encoder', q), ('reference', ref)]:
        y = x-x[0]
        data = dict(excursion_deg=abs(y).max(0), first33_deg=y[step], first100_deg=y[3*step],
                    path_deg=abs(np.diff(y, axis=0)).sum(0))
        for duration, length in [(33, step), (100, 3*step)]:
            # Both 60 Hz phases are eligible for the 33 and 100 ms peak.
            speed = 1000*(y[length:]-y[:-length])/(t[length:]-t[:-length])[:, None]
            data[f'peak{duration}_dps'] = abs(speed).max(0)
        result[key] = data
    return result


def summarize_motion(rows):
    return {name: {metric: stats(r[name][metric] for r in rows) for metric in rows[0][name]}
            for name in ('encoder', 'reference')}


def holds(t, q, ref, step, axes):
    """After the first read confirming a changed target, observe three flat intervals."""
    for j, name in enumerate(axes):
        changes = np.flatnonzero(abs(np.diff(ref[:, j])) > EPS)+1
        for i in changes:
            end = i+3*step
            if end >= len(t) or np.ptp(ref[i:end+1, j]) > EPS:
                continue
            x = q[i:end+1:step, j]-q[i, j]
            lo, hi = sorted((0., x[-1]))
            yield dict(axis=name, start_ms=t[i], span_ms=t[end]-t[i], steps_deg=np.diff(x),
                       travel_deg=sum(abs(np.diff(x))), outside_deg=max(lo-min(x), max(x)-hi),
                       net_deg=x[-1])


def hold_score(rows, axes):
    result = {}
    for name in axes:
        subset = [r for r in rows if r['axis'] == name]
        result[name] = dict(travel_deg=stats(r['travel_deg'] for r in subset),
                            outside_deg=stats(r['outside_deg'] for r in subset),
                            moved=sum(r['travel_deg'] >= .25 for r in subset),
                            outside_008=sum(r['outside_deg'] >= .08-EPS for r in subset))
    return result


def reversals(t, q, issued, wrote):
    """Consecutive ≥2 count movements of opposite signs, including no-write intervals."""
    dq = np.rint(np.diff(q, axis=0)*4096/360).astype(int)
    for i in range(1, len(dq)):
        for j in range(3):
            before, after = dq[i-1:i+1, j]
            if min(abs(before), abs(after)) >= 2 and before*after < 0:
                yield dict(interval=i, read_ms=t[i], axis=PITCH[j], before=before, after=after,
                           held=np.array_equal(issued[i], issued[i-1]), wrote=bool(wrote[i]))


def recorded(readings, attempts):
    out, flat, gaps, ack, status = [], [], [], [], []
    for attempt in attempts:
        rows = [r for r in readings if r['id'] == attempt['id']]
        t = np.array([float(r['read_ms']) for r in rows])
        assert t[0] == 0
        q, issued = [np.array([[float(r[f'{key}_{j}_deg']) for j in PITCH] for r in rows])
                     for key in ('enc', 'cmd')]
        previous = np.vstack((np.zeros(3), issued[:-1]))
        wrote = np.array([int(r['wrote']) for r in rows])
        assert np.all(issued[wrote == 0] == previous[wrote == 0])
        status.extend(float(r['read_duration_ms']) for r in rows)
        gaps.extend(np.diff(t))
        ack.extend(sum(float(r[k+'_ms']) for k in ['sense', 'choose', 'convert', 'ack'])
                   for r in rows if r['wrote'] == '1')
        delay = [response(t, u, x) for u, x in zip(issued.T, q.T)]
        reported = [float(attempt[k+'_ms']) if attempt[k+'_ms'] else None for k in PITCH]
        assert all((a is b is None) or (a is not None and b is not None and abs(a-b)<1)
                   for a, b in zip(delay, reported))
        held = np.all(issued[:-1] == previous[:-1], axis=1)
        out.append(dict(id=int(attempt['id']), reads=len(rows), writes=sum(wrote),
                        first_issued_deg=issued[0], response_ms=delay, span_ms=t[-1],
                        seconds_after_last_write_selection=(t[-1]-t[np.flatnonzero(wrote)[-1]])/1000,
                        held_intervals=sum(held), no_write_intervals=sum(wrote[:-1] == 0),
                        held_moving_axes=(np.rint(abs(np.diff(q, axis=0)[held])*4096/360) >= 2).sum(0),
                        reversals=list(reversals(t, q, issued, wrote)),
                        **motion(t, q, previous, 1)))
        flat.extend(dict(id=attempt['id'], **h) for h in holds(t, q, previous, 1, PITCH))
    return dict(rows=out, reads=len(status), writes=len(ack), period_ms=stats(gaps),
                status_ms=stats(status), sampled_to_ack_ms=stats(ack),
                response_ms={name: stats(r['response_ms'][i] for r in out)
                             for i, name in enumerate(PITCH)},
                holds=flat, hold_summary=hold_score(flat, PITCH), motion=summarize_motion(out))


def optics(readings, images):
    """Age of the newest side frame stamp in a completed R8 read, including misses."""
    samples = []
    for r in readings:
        if int(r['id']) < 51:
            continue
        t = float(r['read_ms'])
        frames = [f for f in images if f['id'] == r['id'] and float(f['read_ms']) == t]
        latest = max((float(f['frame_ms']) for f in frames), default=None)
        samples.append(dict(id=int(r['id']), read_ms=t, count=len(frames),
                            age_ms=t-latest if latest is not None else None,
                            point=any(f['point'] == '1' for f in frames)))
    assert sum(s['count'] for s in samples) == sum(float(f['read_ms']) >= 0 for f in images)
    return dict(samples=samples, reads=len(samples), no_frame=sum(s['count'] == 0 for s in samples),
                multiple=sum(s['count'] > 1 for s in samples), with_point=sum(s['point'] for s in samples),
                age_ms=stats(s['age_ms'] for s in samples))


def blocks(ref, q, envelope):
    """Pair actions at request phase. Retain only complete blocks before the deadline."""
    n = (len(ref)-1)//2
    changes = np.diff(ref[:2*n+1:2], axis=0)
    measured = np.diff(q[:2*n+1:2], axis=0)
    error = ref[1:2*n:2]-(ref[:2*n:2]+ref[2:2*n+1:2])/2
    result = dict(count=n, midpoint_error_deg=abs(error).max(0))
    for key, limit in [('single', CAP), ('three_quarters', 1.5*CAP), ('per100dps', 100/30)]:
        mask = abs(changes) > limit+EPS
        native = abs(np.diff(ref, axis=0)) > limit/2+EPS
        result[key] = dict(any_axis=mask.any(1).sum(), by_axis=mask.sum(0),
                           native_ticks=len(native), over_native=native.any(1).sum())
    for key, x in [('reference', changes), ('encoder', measured)]:
        # Use physical speeds, including the actual elapsed time at Desk.
        too_fast = abs(x[:, 1:4])*30 > envelope[key]['peak33_dps']['maximum']+EPS
        result[key] = dict(outside=too_fast.any(1).sum(), by_axis=too_fast.sum(0),
                           last_outside=too_fast[-1].any())
    return result


def at(x, tick):
    """Linear interpolation for diagnostics, never a controller observation."""
    if not 0 <= tick <= len(x)-1:
        raise ValueError('Out of trace')
    i = int(tick)
    return x[i] if tick == i else x[i]+(tick-i)*(x[i+1]-x[i])


def contact(q, tick):
    pos = at(q, tick)
    return dict(lead_ms=tick*1000/60, delta_deg=pos-q[0],
                last_deg={str(k): pos-at(q, tick-k) for k in DELAYS[1:]},
                bracket_deg=[q[int(tick)]-q[0], q[int(np.ceil(tick))]-q[0]])


def reach(rows, phase='contact'):
    out = {}
    for k in DELAYS:
        time = np.array([r[phase]['lead_ms']/1000-k/60 for r in rows])
        assert min(time) > 0
        speed = abs(np.array([r[phase]['delta_deg'] for r in rows]))/time[:, None]
        bracket = abs(np.array([r[phase]['bracket_deg'] for r in rows]))/time[:, None, None]
        out[str(k)] = dict(need_dps=stats(speed), fastest_axis_dps=stats(speed.max(1)),
                           all100=sum(speed.max(1) <= 100), pitch100=sum(speed[:, 1:4].max(1) <= 100),
                           three_quarters=sum(speed.max(1) <= CAP*60*.75),
                           half=sum(speed.max(1) <= CAP*60*.5),
                           bracket100=(bracket.max(2) <= 100).sum(0),
                           over100_by_axis=(speed > 100).sum(0))
    return out


def recovery_window(q, ref, start, end):
    """Two requests in the same feed. Only use samples through the next cue."""
    assert 0 <= start and start+2 <= end < len(q)
    residual = abs(q[start:end+1]-ref[0]).max(1)
    error_ticks = np.flatnonzero(residual > 1.)
    spare = end-start if not len(error_ticks) else end-start-error_ticks[-1]-1
    return dict(lead_ms=(end-start)*1000/60, delta_deg=q[end]-q[start],
                bracket_deg=[q[end]-q[start]]*2, spare_ms=spare*1000/60,
                peak33_dps=abs(q[start+2:end+1]-q[start:end-1]).max(0)*30,
                final_error_deg=residual[-1])


def events(point):
    """The opening legal_return has no preceding side 1 contact and scores zero."""
    result = []
    for e in point['events']:
        if e.get('side') != 1:
            continue
        if e['kind'] == 'contact':
            result.append(dict(time=e['time'], paid=False))
        if e['kind'] == 'legal_return' and result and not result[-1]['paid']:
            result[-1]['paid'] = True
    assert sum(e['paid'] for e in result) == point['closing_count']-point['opening_count']
    return result


def table(games, envelope):
    rows, flat = [], []
    for number, g in enumerate(games):
        assert g['complete']
        offset = 0
        for point in g['points']:
            obs = point['obs']
            q, ref = np.degrees([o[2:] for o in obs]).transpose(1, 0, 2)
            assert len(q) == len(point['actions']) and abs(np.diff(ref, axis=0)).max() < CAP+EPS
            t = np.arange(len(q))*1000/60
            identifier = dict(game=number, point=point['point_index'])
            flat.extend(dict(**identifier, **h) for h in holds(t, q, ref, 2, AXES))
            requests = [r for r in g['requests'] if offset <= r['tick'] < offset+len(q)]
            assert len(requests) == point['offers']
            ends = [r['tick']-offset for r in requests[1:]]+[len(q)]
            hits = events(point)
            paired = 0
            for request, end in zip(requests, ends):
                start = request['tick']-offset
                contacts = [e for e in hits if start <= 60*e['time'] < end]
                assert len(contacts) <= 1
                paired += len(contacts)
                # Round native substeps before flooring so exact tick contacts stay included.
                tick = round(contacts[0]['time']*60-start, 7) if contacts else None
                hit = contact(q[start:end], tick) if contacts else None
                paid = bool(contacts and contacts[0]['paid'])
                stop = start+int(tick)+1 if hit else end
                # On misses use the observed request-to-end segment, marked separately.
                s = slice(start, stop)
                chosen = ref[start+1:stop]-ref[start]
                delay = [response(t[s], u, x) for u, x in zip(chosen.T, q[s].T)]
                recovery = request.get('recovery')
                lag = (recovery-request['tick'])*1000/60-hit['lead_ms'] if recovery and hit else None
                back = None
                if paid and end < len(q):
                    back = recovery_window(q, ref, recovery-offset, end)
                rows.append(dict(**identifier, tick=request['tick'], first=request is g['requests'][0],
                                 paid=paid, contact=hit, recovery=back, recovery_after_ms=lag, response_ms=delay,
                                 blocks=blocks(ref[s], q[s], envelope), **motion(t[s], q[s], ref[s], 2)))
            assert paired == len(hits)
            offset += len(q)
    assert len(rows) == sum(len(g['requests']) for g in games)
    paid = [r for r in rows if r['paid']]
    assert len(paid) == sum(g['returns'] for g in games)
    return dict(rows=rows, legal=summary(paid, envelope), failures=summary([r for r in rows if not r['paid']], envelope),
                openings=summary([r for r in rows if r['first']], envelope), holds=flat,
                hold_summary=hold_score(flat, AXES))


def summary(rows, envelope):
    hits = [r for r in rows if r['contact']]
    b = [r['blocks'] for r in rows]
    data = dict(requests=len(rows), contacts=len(hits), paid=sum(r['paid'] for r in rows),
                motion=summarize_motion(rows), blocks=sum(x['count'] for x in b),
                response_ms={name: stats(r['response_ms'][i] for r in rows)
                             for i, name in enumerate(AXES)},
                recovery_after_ms=stats(r['recovery_after_ms'] for r in rows),
                midpoint_error_deg=stats(x['midpoint_error_deg'] for x in b))
    recoveries = [r for r in rows if r['recovery']]
    if recoveries:
        data['recovery'] = {k: stats(r['recovery'][k] for r in recoveries)
                            for k in ('lead_ms', 'spare_ms', 'peak33_dps', 'final_error_deg')}
        data['recovery']['endpoint'] = reach(recoveries, 'recovery')
    for key in ['single', 'three_quarters', 'per100dps', 'reference', 'encoder']:
        limit = 'outside' if key in ('reference', 'encoder') else 'any_axis'
        data[key] = dict(blocks=sum(x[key][limit] for x in b),
                         requests=sum(x[key][limit] > 0 for x in b),
                         by_axis=sum(x[key]['by_axis'] for x in b))
        if limit == 'any_axis':
            data[key].update(native_ticks=sum(x[key]['native_ticks'] for x in b),
                             over_native=sum(x[key]['over_native'] for x in b),
                             over_native_requests=sum(x[key]['over_native'] > 0 for x in b))
        if limit == 'outside':
            maximum = envelope[key]['excursion_deg']['maximum']
            data[key].update(negative100=sum(r[key]['first100_deg'] < -.04 for r in rows),
                             positive100=sum(r[key]['first100_deg'] > .04 for r in rows),
                             last=sum(x[key]['last_outside'] for x in b),
                             excursion_outside=sum(r[key]['excursion_deg'][1:4] > maximum for r in rows),
                             outside_first100=sum(abs(r[key]['first100_deg'][1:4]) > maximum for r in rows))
    if hits:
        data.update(lead_ms=stats(r['contact']['lead_ms'] for r in hits),
                    absolute_deg=stats(abs(r['contact']['delta_deg']) for r in hits), endpoint=reach(hits),
                    last_deg={str(k): stats(abs(r['contact']['last_deg'][str(k)]) for r in hits)
                              for k in DELAYS[1:]})
    return data


def read_source():
    raw = {DESK+f: subprocess.check_output(['git', 'show', DESK+f])
           for f in ['attempts.csv', 'readings.csv', 'optical.csv']}
    attempts, readings, images = [list(csv.DictReader(StringIO(v.decode()))) for v in raw.values()]
    assert [int(r['id']) for r in attempts] == list(range(41, 59))
    pins = {k: sha256(v).hexdigest() for k, v in raw.items()}
    desk = {f'R{b}': recorded(readings, [r for r in attempts if r['build'] == str(b)]) for b in (7, 8)}
    desk['R8']['optics'] = optics(readings, images)
    return desk, pins


def main():
    start = process_time()
    desk, recordings = read_source()
    panels = {}
    for key, path in TABLE.items():
        n = 6 if key == 'CL909' else 8
        with gzip.open(path) as stream:
            games = json.load(stream)['games'][:n]
        assert len(games) == n
        panels[key] = table(games, desk['R8']['motion'])
    files = [*TABLE.values(), ROOT/'PROTOCOL.md', Path(__file__), Path('tests/test_desk_bandwidth.py')]
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    data = dict(desk=desk, table=panels, desk_axes=PITCH, table_axes=AXES, cap_deg=CAP,
                pins=pins, recordings=recordings, cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(data, default=lambda x: x.tolist(), allow_nan=False)+'\n')
    print(data['cpu'], {k: v['legal']['paid'] for k, v in panels.items()})


if __name__ == '__main__':
    main()
