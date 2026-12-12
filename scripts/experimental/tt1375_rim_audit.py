"""Reconstruct TT1331's four training wins and test static face access, offline."""
from pathlib import Path

import numpy as np

from . import tt1065_rotary_transfer as rotary
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1375_rim_audit')
PROBES = Path('artifacts/tt1331_native_motion')
SOURCES = ['tt1303_left_windows', 'tt1280_speed_practice']
STOP = np.array([-np.radians(100), -1.69])
PITCHES = (25, 30, 35)


def frame(arm, q):
    poses = arm.pose(q)
    return poses[:, :3], poses[:, 3:] * np.sign(poses[:, 4:5])


def incoming(c, time):
    """Use the state just before the first solver step containing contact."""
    start = np.array(c['ball']) - np.array(c['velocity']) / 480
    dt = np.asarray(time) - (c['time'] - 1/480)
    return start + dt[..., None] * c['incoming'] - (dt**2)[..., None] * [0, 0, 4.905]


def reconstruct(arm, c, packets, start, step, exit_velocity):
    """Eight plausible first-touch samples, interpolating archived encoders."""
    j = step - 1 - start
    assert 0 <= j < len(packets)-1
    q1, q2 = [np.array(p['q']) for p in packets[j:j+2]]
    frac = np.arange(8)/8
    pos, normal = frame(arm, q1 + frac[:, None]*(q2-q1))
    time = (step - 1 + frac)/60
    rel = incoming(c, time) - pos
    radial = np.linalg.norm(np.cross(rel, normal), axis=1)
    depth = np.abs((rel*normal).sum(axis=1))
    gap = np.hypot(np.maximum(radial-.076, 0), np.maximum(depth-.006, 0))
    face = np.degrees(np.arctan2(normal[:, 2], normal[:, 1]))
    # Departure direction proxy shared by both arms. Omit gravity during impact.
    dx, dy, dz = np.asarray(exit_velocity) - c['incoming']
    angle = np.degrees(np.arctan2(dz, dy))
    radii = {}
    for mm in (17, 20, 23):
        hits = np.flatnonzero(gap*1000 <= mm)
        radii[str(mm)] = float(radial[hits[0]]*1000) if len(hits) else None
    return dict(first_radius_mm=radii, tilt_range_deg=[float(face.min()), float(face.max())],
                velocity_change_deg=float(angle), gap_mm=(gap*1000).tolist(),
                radius_mm=(radial*1000).tolist())


def pose(arm, x, pitch, pair):
    """One illustrative posture with forward normal, ignoring actuator dynamics."""
    phi = np.radians(pitch)
    pan = np.arctan2(-x, 1.53+arm.coef[1, 0])
    bend = np.pi - np.arctan2(np.cos(pan)*np.cos(phi), np.sin(phi))
    roll = np.arccos(np.sin(pan)*np.cos(phi)) - np.arctan2(*arm.coef[-2:, 1][::-1])
    q = np.array([pan, *pair, -bend-sum(pair), roll])
    assert np.all(np.abs(q[[0, 3, 4]]) <= [1.9198, 1.6580, 2.7438])
    center, n = frame(arm, q)
    np.testing.assert_allclose(n[0], [0, np.cos(phi), np.sin(phi)], atol=1e-10)
    return center[0], n[0], q


def static(arm, c, x, pitch, pair):
    """Intersect a short gravity arc with a static face at ball-center depth."""
    center, normal, q = pose(arm, x, pitch, pair)
    t = c['time']-1/480
    delta = .026 - (incoming(c, t)-center) @ normal
    speed = normal @ c['incoming']
    dt = 2*delta / (speed - np.sqrt(speed*speed - 19.62*normal[2]*delta))
    b = incoming(c, t+dt)-center
    np.testing.assert_allclose(b @ normal, .026, atol=1e-10)
    return dict(radius_mm=float(np.linalg.norm(np.cross(b, normal))*1000),
                shift_ms=float(1000*dt), q=q.tolist())


def run():
    pins = {str(Path(m.__file__).resolve().relative_to(Path.cwd())): _hash(Path(m.__file__))
            for m in (rotary,)}
    pins[str(rotary.MODEL)] = _hash(rotary.MODEL)

    def read(f):
        pins[str(f)] = _hash(f)
        return _read(f)

    rows = [r for src in SOURCES for r in read(Path('artifacts')/src/'summary.json')['rows']]
    arm = rotary.Arm()
    probes = read(PROBES/'summary.json')['rows']
    matched, controls, screen = [], [], []
    seen = set()
    for r in rows:
        if r['source'] in seen:
            continue
        seen.add(r['source'])
        p = read(Path(r['f']))['points'][r['j']]
        w = p['windows'][r['k']]
        t = w['t']
        c = next((e for e in p['events'] if e['step'] > t and e.get('side') == 1
                  and e['kind'] == 'contact'), None)
        if c is None:
            assert not r['paid']
            continue
        sep = p['events'][p['events'].index(c)+1]
        assert sep.get('collider') == 'learner_racket'
        j = c['step']-1-t
        case = dict(panel=r['panel'], launch=r['launch'], leg=r['k'], prior=r['paid'])
        if j+1 < len(w['ticks']):
            sub = c['time']*60-.125-(c['step']-1)
            q1, q2 = [np.array(z['q']) for z in w['ticks'][j:j+2]]
            center, n = frame(arm, q1+sub*(q2-q1))
            imp = np.asarray(sep['velocity'])-c['incoming']
            tilt = np.arctan2(n[0, 2], n[0, 1])
            prior = dict(error_mm=float(1000*np.linalg.norm(center[0]-c['racket'])),
                         offset_mm=float(1000*np.linalg.norm(np.subtract(c['location'], c['racket']))),
                         change_deg=float(np.degrees(np.arctan2(imp[2], imp[1])-tilt)))
            controls.append(dict(**case, **prior))
        for probe in probes:
            if (probe['panel'],probe['launch']) != (r['panel'],r['launch']):
                continue
            f = PROBES / f"case-{probe['i']:02}.json.gz"
            data = read(f)
            assert pins[str(f)] == probe['digest']
            if data['sight'] != r['x'] or not probe['active']:
                continue
            assert not r['paid'] and data['prior']['hit'] == c['step']
            x0, y0, _, vx, vy, _ = r['onset']
            x = x0 + vx*(-1.53-y0)/vy
            body = w['ticks'][j]['q'][1:3]
            curves = {mode:{str(phi):static(arm, c, x, phi, pair) for phi in PITCHES}
                      for mode,pair in [('prior_pair',body),('stops',STOP)]}
            target = curves['stops']['30']
            crossing = 60*(c['time']-1/480+target['shift_ms']/1000)-t
            # TT480 command stride times the TT994 normalized ceiling of .8.
            spare = {}
            for k in (0,6):
                delta = np.abs(np.array(target['q'])-w['ticks'][k]['ref'][:5])
                spare[str(k)] = float(crossing-k-delta.max()/(.8*5.2/60))
            screen.append(dict(**case, group=probe['group'], spare_controls=spare, **curves))
            if probe['movement']:
                assert data['reissued']['legal']
                record = reconstruct(arm,c,data['packets'],t+6,data['reissued']['hit'],data['velocity'])
                matched.append(dict(**case, **record))
    interior = [r for r in controls if r['offset_mm'] < 70]
    totals = {m:{str(phi):sum(r[m][str(phi)]['radius_mm'] <= 60 for r in screen)
                 for phi in PITCHES} for m in ('prior_pair', 'stops')}
    near = [r for r in screen if r['stops']['30']['radius_mm'] <= 60]
    budget = {}
    for k in ('0', '6'):
        slack = [r['spare_controls'][k] for r in near]
        budget[k] = dict(negative=sum(s < 0 for s in slack), minimum=min(slack), maximum=max(slack))
    stats = dict(reference_budget=budget, unique=len(seen), controls=len(controls), interior=len(interior),
                 center_error_mm=float(np.median([r['error_mm'] for r in controls])),
                 max_interior_gap_deg=max(abs(r['change_deg']) for r in interior),
                 movements=len(matched), screen=len(screen), within_60_mm=totals)
    assert len(matched)==4 and len(screen)==19
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', dict(script=_hash(Path(__file__)), pins=pins, stats=stats,
                                    matched=matched, controls=controls, screen=screen))
    print(stats)


if __name__ == '__main__':
    run()
