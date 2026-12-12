"""Join two fast-wing practice banks and audit archived contact geometry."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .tt1375_rim_audit import frame, incoming, rotary
from .tt4_arena import BALL_RADIUS, GRAVITY, NET_HEIGHT, PADDLE_RADIUS, TABLE_HEIGHT
from .tt4_transfer_trial import _hash, _read, _write

ARTIFACTS = Path('artifacts')
ROOT = ARTIFACTS / 'tt1470_wing_contact'
SOURCES = tuple(ARTIFACTS / name / 'summary.json' for name in (
    'tt1430_mixed_cuts', 'tt1450_wing_lessons', 'tt1460_swept_face'))
BALL_HEIGHT = TABLE_HEIGHT + BALL_RADIUS
NET_TOP = BALL_HEIGHT + NET_HEIGHT
TARGET = np.array([0., .50, BALL_HEIGHT])
ACCEL = np.array([0., 0., GRAVITY / 2])


def direction(velocity):
    x, y, z = velocity
    return np.degrees([np.arctan2(x, y), np.arctan2(z, np.hypot(x, y))])


def minimum_target_impulse(position, incoming_velocity):
    """Find the smallest drag-free impulse landing at TARGET and above the net."""
    displacement = TARGET - position
    cross = -position[1] / displacement[1]
    assert 0 < cross < 1
    height = position[2] + cross * displacement[2]
    lower_time = np.sqrt(max(0., NET_TOP-height) / (ACCEL[2] * cross * (1-cross)))
    roots = np.roots([
        ACCEL @ ACCEL, -ACCEL @ incoming_velocity, 0.,
        displacement @ incoming_velocity, -displacement @ displacement,
    ])
    times = [root.real for root in roots if abs(root.imag) <= 1.e-7 and root.real > lower_time]
    if lower_time > 0:
        times.append(lower_time)
    return min((displacement/t + ACCEL*t - incoming_velocity for t in times), key=np.linalg.norm)


def target_impulse(position, incoming_velocity, impulse):
    """Find a direction at the measured impulse magnitude in drag-free flight."""
    displacement = TARGET - position
    roots = np.roots([
        ACCEL @ ACCEL,
        -2 * (ACCEL @ incoming_velocity),
        incoming_velocity @ incoming_velocity + 2 * (ACCEL @ displacement) - impulse @ impulse,
        -2 * (displacement @ incoming_velocity),
        displacement @ displacement,
    ])
    options = []
    for root in roots:
        if abs(root.imag) > 1.e-7 or root.real <= 0:
            continue
        duration = root.real
        outgoing = displacement / duration + ACCEL * duration
        elapsed = -position[1] / outgoing[1]
        height = position[2] + outgoing[2] * elapsed - ACCEL[2] * elapsed**2
        if 0 < elapsed < duration and height >= NET_TOP:
            options.append(outgoing - incoming_velocity)
    return max(options, key=lambda option: option @ impulse, default=None)


def geometry(arm, record, point):
    window = point['windows'][record['leg']]
    start = window['t']
    events = [event for event in point['events'] if event['step'] > start]
    index = next((i for i, event in enumerate(events)
                  if event['kind'] == 'contact' and event.get('side') == 1), None)
    if index is None:
        assert not record['touched']
        return dict(contact='miss')

    first, last = events[index:index + 2]
    assert record['touched'] and last['collider'] == 'learner_racket'
    np.testing.assert_allclose(last['velocity'], record['checks'][2]['exit'], atol=1.e-7, rtol=0)
    step = first['step'] - 1
    fraction = first['time'] * 60 - .125 - step
    assert -.00001 <= fraction < 1
    q0, q1 = [np.asarray(packet['q']) for packet in window['ticks'][step-start:step-start+2]]
    center, normal = frame(arm, q0 + fraction * (q1 - q0))
    center, normal = center[0], normal[0]
    offset = incoming(first, first['time'] - 1/480) - center
    radius = np.linalg.norm(np.cross(offset, normal))
    velocity = np.asarray(last['velocity'])
    v0 = np.asarray(first['incoming'])
    position = np.asarray(last['ball'])
    impulse = velocity - v0
    goal = target_impulse(position, v0, impulse)
    minimum = minimum_target_impulse(position, v0)
    duration = (velocity[2] + np.sqrt(velocity[2]**2 + 2*GRAVITY*(position[2]-BALL_HEIGHT))) / GRAVITY
    floor_xy = position[:2] + velocity[:2] * duration
    return dict(contact='rim' if radius > PADDLE_RADIUS else 'interior', radius_mm=1000*radius,
                center_error_mm=1000*np.linalg.norm(first['racket']-center),
                face_angles_deg=direction(normal).tolist(), exit=velocity.tolist(),
                impulse_angles_deg=direction(impulse).tolist(), floor_xy=floor_xy.tolist(),
                impulse_speed=np.linalg.norm(impulse), target_min_impulse_speed=np.linalg.norm(minimum),
                target_impulse_change_deg=None if goal is None else (direction(goal)-direction(impulse)).tolist())


def audit():
    read = lru_cache(maxsize=12)(_read)
    prior, lessons, sweep = [{row['prefix']: row for row in read(path)['rows']} for path in SOURCES]
    arm = rotary.Arm()
    rows = []
    paths = set(SOURCES) | {rotary.MODEL}
    for prefix, sweep_row in sweep.items():
        record, lesson_row = prior[prefix], lessons[prefix]
        assert record['launch'] == lesson_row['launch'] == sweep_row['launch']
        assert record['family'] == lesson_row['family'] == sweep_row['family']
        assert record['paid'] == lesson_row['paid'] == lesson_row['legal'][0] == sweep_row['legal'][0]
        path = Path(record['f'])
        paths.add(path)
        rows.append(dict(prefix=prefix, launch=record['launch'], panel=record['panel'], slot=record['slot'],
                         point=record['point'], leg=record['leg'], prior=record['paid'],
                         lesson_legal=sum(lesson_row['legal'][1:]), sweep_legal=sum(sweep_row['legal'][1:]),
                         **geometry(arm, record, read(path)['points'][record['point']])))
    return dict(pins={str(path): _hash(path) for path in sorted(paths)}, rows=rows)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / 'summary.json', audit())
