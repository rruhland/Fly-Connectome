"""Compare two already measured action changes. No fitting, renderer, or native replay."""
from pathlib import Path
from functools import lru_cache
import numpy as np

from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path('artifacts/tt567_delay_inverse')
EARLIER = Path('artifacts/tt559_learner_body')


def measure(contact, events):
    if contact is None:
        return None
    departure = None
    for e in events:
        if e['time'] < contact['time']:
            continue
        if e['kind'] == 'separation' and e['collider'] == 'learner_racket':
            departure = e
            break
        if e['kind'] == 'contact' and e['time'] > contact['time']:
            break
    return dict(time=contact['time'], location=contact['location'], racket=contact['racket'],
                separation_time=None if departure is None else departure['time'],
                velocity=None if departure is None else departure['velocity'])


def difference(a, b):
    if a is None or b is None:
        return None
    A, B = (np.asarray(z['location']) for z in (a, b))
    ar, br = (np.asarray(z['racket']) for z in (a, b))
    subset = dict(contact_time_delta_ms=(b['time'] - a['time']) * 1000.,
                  contact_point_shift_mm=float(np.linalg.norm(B-A) * 1000.),
                  racket_origin_shift_mm=float(np.linalg.norm(br-ar) * 1000.),
                  r_relative_contact_shift_mm=float(np.linalg.norm((B-br)-(A-ar)) * 1000.),
                  contact_radius_change_mm=float((np.linalg.norm(B-br)-np.linalg.norm(A-ar)) * 1000.))
    if a['velocity'] is None or b['velocity'] is None:
        return subset
    u, v = (np.asarray(z['velocity']) for z in (a, b))
    speed, new_speed = np.linalg.norm(u), np.linalg.norm(v)
    dot = float(np.clip(u @ v / max(speed * new_speed, 1.e-10), -1., 1.))
    elev = lambda f: float(np.degrees(np.arctan2(f[2], np.linalg.norm(f[:2]))))
    return dict(**subset, departure_vector_change_mps=float(np.linalg.norm(v-u)),
                outgoing_direction_shift_deg=float(np.degrees(np.arccos(dot))),
                outgoing_speed_change_mps=float(new_speed-speed),
                outgoing_forward_change_mps=float(v[1]-u[1]),
                outgoing_up_change_mps=float(v[2]-u[2]),
                outgoing_elevation_change_deg=elev(v)-elev(u),
                departure_time_delta_ms=(b['separation_time']-a['separation_time'])*1000.)


def summarize(rows):
    summary = {}
    for key in sorted({k for r in rows for k in (r['difference'] or {})}):
        a = np.asarray([r['difference'][key] for r in rows if r['difference'] and key in r['difference']])
        summary[key] = dict(n=len(a), median=float(np.median(a)), median_abs=float(np.median(abs(a))),
                            minimum=float(a.min()), maximum=float(a.max()))
    return summary


def main():
    pins = {}

    @lru_cache(maxsize=32)
    def load(path):
        pins[str(path)] = _hash(path)
        return _read(path)

    p = load(ROOT/'physical-protocol.json')
    latest = []
    for c in p['cases']:
        a = load(ROOT/f"case-{c['index']:02}-{c['id']}.json.gz")
        assert a['native_contrast']['same_incoming'] and a['source_zero_bitwise']
        zero, lead = (a['branches'][k] for k in ('zero','lead'))
        x, y = (measure(z['target_contact'], z['events']) for z in (zero, lead))
        latest.append(dict(id=c['id'], leg=c['leg'], width=c['width'], kind=c['kind'],
                           zero=x, alternative=y, difference=difference(x,y)))

    prior = []
    for c in load(EARLIER/'protocol.json')['cases']:
        if c['paid'] or c.get('known_exact_regression_diagnostic'):
            continue
        f = EARLIER/f"{c['index']:02}-{c['id']}-half.json.gz"
        if not f.exists():
            continue
        b = load(f)
        if not b['matched'] or not b['graded']['powered']:
            continue
        assert b['graded']['legal'] and not b['original']['legal']
        a = load(Path(c['source']))['points'][c['point_index']]

        def extract(z):
            v = z['placements']['delivered'][c['leg']]
            return measure(v['near_contact'],z['events'])

        x,y = map(extract,(a,b))
        prior.append(dict(id=c['id'],leg=c['leg'],width=c['width'],zero=x,alternative=y,difference=difference(x,y)))
    assert len(prior) == 11

    _write(ROOT/'departure-comparison.json',dict(
        scope='Retrospective descriptive contrasts from saved native contact and first near-racket separation. '
              'TT567 was deficit-enriched and used TT503. TT559 uses the eleven half-mentor successes selected '
              'by outcome against TT553 on different actual arrivals. This is not the average difference '
              'between intervention classes or a causal comparison at a shared state across studies. '
              'Racket origin is the contact ledger origin, not calibrated blade centroid. '
              'Relative contact shift uses world axes and thus does not factor out blade rotation. '
              'No absent alignment, contact or separation is filled with zero.',
        pins=pins, tt567=latest, tt559_powered_rescues=prior,
        tt567_all=summarize(latest), tt567_failed_receipts=summarize([x for x in latest if x['kind']!='legal']),
        tt559_summary=summarize(prior)))


if __name__ == '__main__':
    main()
