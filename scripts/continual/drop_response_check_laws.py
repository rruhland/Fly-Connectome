"""CL1778. Law-dependent sensitivity at the second apparent low. Public marks only."""
import argparse
import gzip
import json
from math import exp, expm1, log1p
from pathlib import Path

from . import drop_response_check_score as study
from . import drop_response_check as eye

LOCK = '8f9dc69b645eebaf35592aef91f5f63d144ec6224469fad41a8da3c00e2fb286'
ROOT = study.ROOT


def law(e, damping=False, disk=False):
    """Match the specified coefficient at a 2 m/s central impact (CL1549)."""
    q = .027 if disk else 0.
    e += (1.+e)*q
    a = 0.
    if damping:
        lo, hi = 0., 1./e
        for _ in range(48):
            b = (lo+hi)*.5
            if log1p(-b*e)+b*e > log1p(b)-b:
                lo = b
            else:
                hi = b
        a = b/2.
    return dict(e=e, a=a, q=q)


LAWS = dict(weak=law(.46), constant=law(.62), speed=law(.62, True),
            disk=law(.62, False, True), both=law(.62, True, True), lively=law(.84))


def closing(law, jump, edge):
    """Inverse speed X and derivative w.r.t. jump. Edge is radius / disk radius."""
    if jump < 0 or not 0 <= edge <= 1:
        raise ValueError('Out of range')
    r = 1.+law['q']*(1.+4.*edge**2)
    a = law['a']
    if not a:
        return jump*r/(1.+law['e']), r/(1.+law['e'])
    z = a*r*jump
    if z < .0001:
        return (z/2+z*z/12-z**4/720)/a, r*(.5+z/6-z**3/180)
    h = -expm1(-z)
    return (z/h-1.)/a, r*(h-z*exp(-z))/h**2


def envelope(law, incoming, outgoing):
    """Outer bounds over the independent speed ranges and every radial position."""
    d0, d1 = incoming
    v0, v1 = outgoing
    if not (0 <= d0 <= d1 and 0 <= v0 <= v1):
        raise ValueError('Invalid speed range')

    def required(d, radius):
        return 1000*(closing(law, d+eye.TARGET, radius)[0]-d)

    def increment(d, v, radius):
        return max(0., 1000*(closing(law, d+eye.TARGET, radius)[0]-closing(law, d+v, radius)[0]))

    # Convex X makes the absolute target convex in d. Its minimum can be interior.
    a, b = d0, d1
    for _ in range(48):
        mid = .5*(a+b)
        if closing(law, mid+eye.TARGET, 0.)[1] < 1.:
            a = mid
        else:
            b = mid
    minimum = min(required(d, 0.) for d in (d0, d1, a))
    maximum = max(required(d, 1.) for d in (d0, d1))
    return dict(required=[minimum, maximum], added=[increment(d0, v1, 0.), increment(d1, v0, 1.)])


def rectangle(marks, lift, clock, fit):
    i = eye.second(marks)
    window = marks[i-3:i+3]
    dt = [m.stamp-marks[i].stamp if clock == 'stamp' else 33.28*(j-3)
          for j, m in enumerate(window)]
    heights = [fit['scale']*m.gap+eye.interpolated(lift, marks[i].stamp+t-fit['age'])
               for m, t in zip(window, dt)]
    forward = eye.launch(dt, heights, 5.)
    reverse = eye.launch([-t for t in reversed(dt)], heights[::-1], 5.)
    if (not forward or not reverse or reverse['upper'] <= 0.
            or forward['upper'] != fit['upper'] or forward['lower'] != fit['lower']
            or abs(forward['time'][0]+reverse['time'][1]) > 1.e-8
            or abs(forward['time'][1]+reverse['time'][0]) > 1.e-8):
        raise ValueError('Time reversal not supported')
    return dict(clock=clock, age=fit['age'], scale=fit['scale'],
                incoming=[max(reverse['lower'], 0.), reverse['upper']],
                outgoing=[max(forward['lower'], 0.), forward['upper']])


def summarize(boxes):
    def join(pairs):
        return [min(a for a, _ in pairs), max(b for _, b in pairs)]

    report = {k:join([b[k] for b in boxes]) for k in ('incoming', 'outgoing')}
    for name, settings in LAWS.items():
        spans = [envelope(settings, b['incoming'], b['outgoing']) for b in boxes]
        report[name] = {k:join([s[k] for s in spans]) for k in ('added', 'required')}
    return report


def compute():
    pins = {}
    for p in (Path(__file__), Path(study.__file__), Path(eye.__file__),
              ROOT/'LAWS.md', ROOT/'results.json.gz', Path('scripts/continual/impact_law.py')):
        study.source(p, pins)
    if pins[str(ROOT/'LAWS.md')] != LOCK:
        raise ValueError('Protocol mismatch')
    observed = json.loads(gzip.decompress((ROOT/'results.json.gz').read_bytes()))
    rows = []
    for (i, marks, lift), row in zip(study.desk(pins), observed['desk'], strict=True):
        case = row['cases']['wide']
        if i != row['id'] or case['status'] != 'estimated':
            raise ValueError('Expected an estimated activation')
        boxes = [rectangle(marks, lift, c, fit) for c, profile in case['profiles'].items()
                 for fit in profile['fits']]
        rows.append(dict(id=i, edge=case['beyond_disk'], boxes=boxes, all=summarize(boxes),
                         center_scale=summarize([b for b in boxes if b['scale']==20.])))
    if any(pins[k] != v for k, v in observed['pins'].items() if k in pins):
        raise ValueError('Different sources')
    return dict(pins=pins, laws=LAWS, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record', action='store_true')
    args = p.parse_args()
    result = compute()
    path = ROOT/'laws.json'
    data = json.dumps(result, allow_nan=False, separators=(',', ':')).encode()+b'\n'
    if args.record:
        with path.open('xb') as out:
            out.write(data)
    elif path.read_bytes() != data:
        raise ValueError('Law replay differs')
    for r in result['rows']:
        s = r['all']
        print(r['id'], [round(v*1000) for v in s['incoming']],
              [[round(v) for v in s[name]['required']] for name in LAWS],
              [round(s[name]['added'][0]) for name in LAWS])


if __name__ == '__main__':
    main()
