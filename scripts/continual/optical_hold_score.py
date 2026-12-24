"""CL852. Image and encoder estimates, then separate evaluation against face travel."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path('artifacts/cl852_optical_hold')
METHODS = ('nominal', 'stale', 'side', 'wrist', 'both')


def series(rows):
    seen = [(stamp, read, mark[1], mark[2]) for stamp, read, mark in rows if mark is not None]
    if len(seen) < 2:
        return None
    stamps, reads, y, radii = np.asarray(seen).T
    if not np.all((reads >= stamps) & np.isfinite(radii)) or np.any(np.diff(stamps) <= 0):
        raise ValueError('Invalid observations')
    return stamps, reads, y, radii


def delta(view, start, age):
    """Interpolated travel with when it became available, or a stale read."""
    if view is None:
        return None
    stamps, reads, y, _ = view
    ts = np.array([start, start+3])/30
    if age is None:
        idx = np.searchsorted(reads, ts, side='right')-1
        if min(idx) < 0:
            return None
        values = y[idx]
    else:
        query = ts+age
        idx = np.searchsorted(stamps, query)
        if max(idx) >= len(stamps) or min(query) < stamps[0]:
            return None
        values = np.interp(query, stamps, y)
    return float(values[0]-values[1]), float(reads[idx[-1]])


def estimates(s, w, nominal, age):
    """No tool or timing labels. Train on data received by expiry only."""
    side, wrist = series(s), series(w)
    if side is None or wrist is None or not any(side[1] < 0):
        raise ValueError('No pre-expiry support')
    scale = 76./np.median(side[3][side[1] < 0])
    x, y = [], []
    for i in range(-16, -6):
        a, b = delta(side, i, age), delta(wrist, i, age)
        if a and b and max(a[1], b[1]) <= 0.:
            x.append(b[0])
            y.append(scale*a[0]-nominal[i+18])
    slope = float(np.dot(x, y)/(np.dot(x, x)+4.))
    rows = []
    for i in [*range(-6, -2), *range(13)]:
        a, b, old = delta(side, i, age), delta(wrist, i, age), delta(side, i, None)
        j = float(nominal[i+18])
        obs = dict(i=i, nominal=j)
        if a and b and old:
            z, v = float(a[0]*scale), j+b[0]*slope
            obs.update(side=z, wrist=v, both=.5*(z+v), stale=float(old[0]*scale),
                       delay_ms=1000*(max(a[1], b[1])-(i+3)/30),
                       side_delay_ms=1000*(a[1]-(i+3)/30))
        rows.append(obs)
    return rows, slope, len(x)


def score(records):
    rows, fits = [], []
    for r in records:
        q = np.array(r['counts'])
        z = q*r['step']@np.array(r['lever'])
        nominal = z[3:]-z[:-3]
        for blade in (0, 1):
            for mount in (0, 1):
                s, w = r['marks'][f's{blade}'], r['marks'][f'w{blade}{mount}']
                for clock, age in dict(receipt=0., fixed=.050, carry=r['carry'], oracle=r['age']).items():
                    obs, slope, n = estimates(s, w, nominal, age)
                    common = dict(seed=r['seed'], blade=blade, mount=mount, clock=clock,
                                  assigned=r['assigned'] == blade == mount)
                    fits.append(dict(**common, slope=slope, count=n))
                    for o in obs:
                        k = o['i']+18
                        heights = r['heights'][f's{blade}']
                        joint = q[k:k+4] == q[k]
                        rows.append(dict(**common, **o, shoulder=bool(joint[:, 0].all()),
                                         pitch=bool(joint.all()), truth=heights[k+3]-heights[k]))
    return rows, fits


def summarize(rows):
    complete = [r for r in rows if 'both' in r]
    out = dict(n=len(rows), missing=len(rows)-len(complete))
    if not complete:
        return out
    for name in ('delay_ms', 'side_delay_ms'):
        v = [r[name] for r in complete]
        out[name] = [float(np.median(v)), max(v)]
    z = np.array([r['truth'] for r in complete])
    out['positive'] = int(sum(abs(z) >= 1.))
    out['negative'] = int(sum(abs(z) <= .3))
    for k in METHODS:
        pred = np.array([r[k] for r in complete])
        error = pred-z
        out[k] = dict(mae=float(abs(error).mean()), bias=float(error.mean()), worst=float(abs(error).max()),
                      hit=int(sum((abs(z) >= 1.) & (abs(pred) >= 1.) & (pred*z > 0))),
                      false=int(sum((abs(z) <= .3) & (abs(pred) >= 1.))))
    return out


def verify_streams(source):
    """Post hoc timing and centering check against the original with-ball run."""
    saved = {r['seed']: r for path in source['hashes'] if '/part-' in path
             for r in json.loads(gzip.decompress(Path(path).read_bytes())) if r['role'] == 'carry'}
    deviations, side_stamps, wrist_stamps, missing, times = [], 0, 0, 0, 0
    for r in source['records']:
        origin = r['stop']/30
        prior = [d for d in saved[r['seed']]['detections'] if d['gate']['read'] >= origin-20/30-1.e-8]
        key = str(r['assigned'])
        side = [row for row in r['marks']['s'+key] if row[1] <= 0]
        wrist = r['marks']['w'+2*key]
        for old, (stamp, read, face) in zip(prior, side, strict=True):
            assert abs(stamp+origin-old['gate']['stamp']) < 1.e-8
            assert abs(read+origin-old['gate']['read']) < 1.e-8
            side_stamps += 1
            if old['wrist']:
                times += 1
                wrist_stamps += int(any(abs(t+origin-old['wrist']['stamp']) < 1.e-8 and at <= read
                                        for t, at, _ in wrist))
            if face is not None and old['face'] is not None:
                deviations.append(abs(face[1]-old['face'][1]))
            else:
                missing += 1
    return dict(side_stamps=side_stamps, wrist_compared=times, wrist_matched=wrist_stamps,
                vertical_equal=deviations.count(0.), missing=missing,
                median_px=float(np.median(deviations)), worst_px=max(deviations))


def report():
    raw = (ROOT/'marks.json.gz').read_bytes()
    source = json.loads(gzip.decompress(raw))
    for p, digest in source['hashes'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == digest
    rows, fits = score(source['records'])
    def select(k, clock):
        return [r for r in rows if r['clock'] == clock and
                (r['assigned'] if k == 'assigned' else str(r['blade'])+str(r['mount']) == k)]
    groups = {}
    for k in ('assigned', '00', '01', '10', '11'):
        groups[k] = {}
        for clock in ('receipt', 'fixed', 'carry', 'oracle'):
            data = select(k, clock)
            post = [r for r in data if r['i'] >= 0]
            groups[k][clock] = dict(post=summarize(post), before=summarize([r for r in data if r['i'] < 0]),
                                    shoulder=summarize([r for r in post if r['shoulder']]),
                                    pitch=summarize([r for r in post if r['pitch']]))
    assigned = select('assigned', 'carry')
    cases = {}
    for rec in source['records']:
        chosen = [r for r in assigned if r['seed'] == rec['seed'] and r['i'] >= 0]
        cases[str(rec['seed'])] = dict(age=rec['age'], carry=rec['carry'], stop=rec['stop'], extra=rec['extra'],
                                      blade=rec['assigned'], post=summarize(chosen),
                                      shoulder=summarize([r for r in chosen if r['shoulder']]))
    return dict(hash=sha256(raw).hexdigest(), groups=groups, cases=cases, fits=fits, rows=rows,
                check=verify_streams(source))


if __name__ == '__main__':
    start = process_time()
    out = report()
    raw = json.dumps(out.pop('rows'), separators=(',', ':'), allow_nan=False).encode()
    (ROOT/'windows.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    (ROOT/'results.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    print('CPU', process_time()-start)
