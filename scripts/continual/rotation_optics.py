"""CL1492. Offline rotation visibility with paired synthetic sphere textures."""
import csv
from dataclasses import dataclass, replace
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
from .desk_cameras import Frame, Rig, Sensor, RADIUS

ROOT = Path('artifacts/cl1492_rotation_optics')
SOURCE = 'aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/'
TRIALS = 32
VIEWS = ('side', 'wrist', 'both')
LEADS = ('100', 'activation', '67', '0')
SIZE = 128


@dataclass(frozen=True)
class Panel:
    diameter: float = .008
    withdraw: float = 0.
    sensor: Sensor = Sensor()
    slow: bool = False
    occluded: bool = False
    spin: str = 'paired'


PANELS = dict(
    reference=Panel(), small=Panel(.004), farther=Panel(withdraw=.20),
    occlusion=Panel(occluded=True), short=Panel(sensor=Sensor(shutter=.004)),
    auto=Panel(sensor=Sensor(shutter=.046, age=.060, gain=1.), slow=True),
    blank=Panel(0.), still=Panel(spin='still'), gentle=Panel(spin='gentle'),
    # Sensitivity check added after first rendering of the primary condition.
    early=Panel(sensor=Sensor(age=.020)), late=Panel(sensor=Sensor(age=.060)))


def records():
    rows, pins = {}, {}
    for key in ('attempts', 'optical'):
        data = subprocess.check_output(['git', 'show', SOURCE + key + '.csv'])
        pins[key] = hashlib.sha256(data).hexdigest()
        rows[key] = list(csv.DictReader(io.StringIO(data.decode())))
    tracks = []
    for attempt in rows['attempts']:
        if attempt['build'] != '8':
            continue
        group = [r for r in rows['optical'] if r['id'] == attempt['id']]
        cross = int(attempt['crossing_ms']) if attempt['crossing_ms'] else None
        height = max(float(r['gap_r']) for r in group if float(r['read_ms']) <= 0) * RADIUS
        tracks.append((int(attempt['id']), cross, height, group))
    return tracks, pins


def spins():
    """Reproduce only CL1420's development draw used for CL1490/1491 first releases."""
    values = []
    for seed in range(142001, 142029, 9):
        rng = np.random.default_rng(1420100 + seed)
        _, sign = rng.choice([-1, 1], 2)
        rng.uniform(.035, .103)
        values.append(np.r_[sign * rng.uniform(17., 35.), rng.uniform(-5., 5., 2)])
    return np.array(values)


def measure(crop, origin, camera):
    """Find the orange silhouette and dark interior using only decoded pixels and nominal lens."""
    b, g, r = cv2.split(crop)
    region = ((r > 176) & (b < 104) & (g > 70)).astype(np.uint8)
    contour = max(cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                  key=cv2.contourArea, default=None)
    if contour is None or cv2.contourArea(contour) < 80:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    radius = .5 * min(w, h)
    if radius < 6:
        return None
    center = np.array([x + (w - 1) * .5, y + (h - 1) * .5])
    # A bright orange rim may remain around a motion-blurred dark spot.
    disk = np.zeros_like(region)
    cv2.circle(disk, tuple(np.rint(center).astype(int)), int(.86 * radius), 1, -1)
    dark = cv2.subtract(168, r) * disk
    m = cv2.moments(dark)
    if m['m00'] < 85:
        return None
    mark = np.array([m['m10'], m['m01']]) / m['m00']
    principal = np.array([camera.width - 1, camera.height - 1]) * .5
    points = np.array([center, mark]) + origin - principal
    rays = np.column_stack([points, [camera.focal] * 2]) @ camera.axes
    norms = np.linalg.norm(rays, axis=1)
    c, q = rays / norms[:, None]
    offset = (q * (c @ q) - c) * norms[0] / radius
    if offset @ offset >= 1.:
        return None
    normal = offset - q * math.sqrt(1. - offset @ offset)
    if np.linalg.norm(normal[1:]) < .45:
        return None
    return math.atan2(normal[2], normal[1])


def infer(frames):
    """Only one view at a time. Do not infer sign from a single angle."""
    votes = []
    for j, (stamp, angle) in enumerate(frames):
        if angle is None:
            continue
        for earlier, old in frames[:j]:
            dt = (stamp - earlier) / 1000
            if old is None or not .018 <= dt <= .080:
                continue
            turn = math.remainder(angle - old, math.tau)
            if max(.31, 9 * dt) < abs(turn) < 2.9:
                votes.append(1 if turn > 0 else -1)
    return votes


def decision(votes):
    return 0 if not votes or min(votes) != max(votes) else votes[0]


def schedule(track, wrist, panel):
    """Use actual read availability. A synthetic clock is needed for the wrist and auto."""
    ident, cross, height, rows = track
    release = cross - math.sqrt(2 * (height - .026) / 9.81) * 1000
    period = 48 if panel.slow else 32
    phase = np.random.default_rng(149200 + ident + 100 * wrist).uniform(0, period)
    prev = -math.inf
    for row in rows:
        read = float(row['read_ms'])
        if read >= cross:
            break
        if wrist or panel.slow:
            stamp = phase + period * math.floor((read - (1 if wrist else 5) - phase) / period)
        else:
            stamp = float(row['frame_ms'])
        if stamp <= prev:
            continue
        prev = stamp
        if not (int(row['wrist']) if wrist else row['ball_radius_ratio']):
            continue
        times = panel.sensor.exposure(stamp / 1000) - release / 1000
        if panel.occluded and times[0] < .020:
            continue
        yield read, stamp, times


def directions(axes, times, vectors):
    """Rodrigues rotation for each trial. Held until synthetic release."""
    magnitude = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.maximum(magnitude, 1.e-9)
    phase = magnitude * np.maximum(0., times)
    c, s = np.cos(phase)[:, :, None], np.sin(phase)[:, :, None]
    along = (unit * (unit * axes).sum(axis=1, keepdims=True))[:, None, :]
    return axes[:, None, :] * c + np.cross(unit, axes)[:, None, :] * s + along * (1 - c)


def render(camera, height, times, normals, panel, seed, wrist):
    """Offline rasterization in a JPEG-block-aligned crop. Resolve the visible sphere by rays."""
    sensor = panel.sensor
    centers = np.zeros((len(times), 3))
    centers[:, 2] = height - 4.905 * np.maximum(0., times) ** 2
    mid = camera.project(centers[len(times) // 2])
    origin = (16 * np.rint((mid - SIZE / 2) / 16)).astype(int)
    origin = np.clip(origin, 0, [camera.width - SIZE, camera.height - SIZE])
    pixels = np.indices((SIZE, SIZE))[::-1].reshape(2, -1).T + origin
    offsets = pixels - np.array([camera.width - 1, camera.height - 1]) * .5
    rays = np.column_stack([offsets, np.full(len(pixels), camera.focal)]) @ camera.axes
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    mark = np.zeros((len(normals), len(rays)), np.uint8)
    ball = np.zeros(len(rays), np.uint8)
    cosine = math.sqrt(1 - (panel.diameter / (2 * RADIUS)) ** 2)
    for k, delta in enumerate(centers - camera.eye):
        along = rays @ delta
        inside = along ** 2 + RADIUS ** 2 - delta @ delta
        idx = np.flatnonzero(inside > 0.)
        ball[idx] += 1
        if panel.diameter:
            point = rays[idx] * (along[idx] - np.sqrt(inside[idx]))[:, None]
            surface = (point - delta) / RADIUS
            mark[:, idx] += (normals[:, k] @ surface.T > cosine)
    floor = np.array([161., 166., 168.])
    orange = np.array([15., 126., 248.])
    base = floor + ball[:, None] * ((orange - floor) / len(times))
    table = np.rint(np.clip(sensor.gain * (base + np.arange(len(times) + 1)[:, None, None]
                            * ((24. - orange) / len(times))), 0, 255)).astype(np.uint8)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0., 3., (SIZE, SIZE)).astype(np.int16)
    channels = cv2.merge([noise] * 3)
    cache = {}
    indices = np.arange(len(rays))
    for row in mark:
        key = row.tobytes()
        if key in cache:
            yield cache[key]
            continue
        image = table[row, indices].reshape(SIZE, SIZE, 3)
        image = cv2.add(image, channels, dtype=cv2.CV_8U)
        image = cv2.GaussianBlur(image, (5, 5), 1.15)
        if wrist:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        ok, packet = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, sensor.quality])
        if not ok:
            raise ValueError('Encoding failure')
        crop = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        if wrist:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        cache[key] = packet.tobytes(), measure(crop, origin, camera)
        yield cache[key]


def setup(ident, panel):
    # The trial order is always 32 positive, 32 negative. No labels go to the reader.
    axes = np.random.default_rng(1492000 + ident).normal(size=(TRIALS, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    values = np.tile(spins(), (TRIALS // 4, 1))
    values[:, 0] = abs(values[:, 0])
    if panel.spin == 'still':
        values[:] = 0.
    elif panel.spin == 'gentle':
        values[:] = [5., 0., 0.]
    return np.tile(axes, (2, 1)), np.vstack([values, values * [-1., 1., 1.]])


def lens(panel, wrist):
    rig = Rig()
    camera = rig.wrist(Frame(None, np.zeros(3), np.eye(3))) if wrist else rig.table()
    return replace(camera, eye=camera.eye - panel.withdraw * camera.axes[2])


def observe(track, panel, wrist):
    ident, _, height, _ = track
    axes, vectors = setup(ident, panel)
    camera = lens(panel, wrist)
    frames = []
    for read, stamp, times in schedule(track, wrist, panel):
        seed = int(round((stamp + 500) * 100)) + (ident + 100 * wrist) * 100000
        normals = directions(axes, times, vectors)
        sequence = render(camera, height, times, normals, panel, seed, wrist)
        raw, marks = zip(*sequence)
        same = [a == b for a, b in zip(raw[:TRIALS], raw[TRIALS:], strict=True)]
        frames.append((read, stamp, same, marks))
    return frames


def grade(track, panel):
    _, cross, _, _ = track
    frames = [observe(track, panel, wrist) for wrist in (False, True)]
    out = {}
    for lead in LEADS:
        stop = 0. if lead == 'activation' else cross - int(lead)
        eligible = [[f for f in view if f[0] <= stop] for view in frames]
        votes = [[infer([(stamp, marks[i]) for _, stamp, _, marks in view])
                  for i in range(2 * TRIALS)] for view in eligible]
        votes.append([a + b for a, b in zip(*votes, strict=True)])
        same = [[all(s[i] for _, _, s, _ in view) for i in range(TRIALS)] for view in eligible]
        same.append([a and b for a, b in zip(*same, strict=True)])
        grades = {}
        for view, exact, ballots in zip(VIEWS, same, votes, strict=True):
            calls = [decision(v) for v in ballots]
            grades[view] = dict(identical=sum(exact), equal=[i for i, eq in enumerate(exact) if eq],
                                positive=calls[:TRIALS], negative=calls[TRIALS:])
        out[lead] = dict(images=[len(view) for view in eligible], views=grades)
    return out


def summarize(tracks, stationary=False):
    totals = {}
    for lead in LEADS:
        totals[lead] = {}
        for view in VIEWS:
            groups = [r[lead]['views'][view] for r in tracks.values()]
            same = sum(g['identical'] for g in groups)
            scores = dict(identical=same, pairs=len(groups) * TRIALS)
            if stationary:
                # Both members here are the very same zero-spin control.
                calls = [value for g in groups for value in g['positive']]
                scores.update(false_sign=len(calls) - calls.count(0), abstain=calls.count(0))
                totals[lead][view] = scores
                continue
            for name, label in [('positive', 1), ('negative', -1)]:
                calls = [value for g in groups for value in g[name]]
                scores[name] = dict(matched=calls.count(label), opposite=calls.count(-label),
                                    abstain=calls.count(0))
            totals[lead][view] = scores
    return totals


def scale(tracks, panel, wrist):
    camera = lens(panel, wrist)
    distances, diameters, translation = [], [], []
    for track in tracks:
        _, cross, height, _ = track
        if cross is None:
            continue
        point = np.array([0., 0., height])
        distances.append(np.linalg.norm(camera.eye - point))
        diameters.append(min(np.ptp(camera.sphere(point), axis=0)))
        for read, _, times in schedule(track, wrist, panel):
            if cross - read < 100 or times[-1] <= 0:
                continue
            ends = np.array([[0., 0., height - 4.905 * max(0., t) ** 2]
                             for t in (times[0], times[-1])])
            x, y = camera.project(ends)
            translation.append(np.linalg.norm(x - y))
    return dict(distance_m=np.percentile(distances, [0, 50, 100]).tolist(),
                narrow_span_px=np.percentile(diameters, [0, 50, 100]).tolist(),
                motion_px=np.percentile(translation, [0, 50, 100]).tolist())


def run():
    cv2.setNumThreads(1)
    tracks, pins = records()
    report = dict(source=SOURCE, sha256=pins, versions=dict(cv2=cv2.__version__, numpy=np.__version__),
                  clock_ids=[t[0] for t in tracks], missing=[i for i, x, _, _ in tracks if x is None],
                  crossings={i: x for i, x, _, _ in tracks}, heights={i: h for i, _, h, _ in tracks},
                  spins=spins().tolist(), protocols={}, results={})
    report['scale'] = {name: {view: scale(tracks, PANELS[name], view == 'wrist')
                              for view in VIEWS[:2]} for name in ('reference', 'farther')}
    for file in [Path(__file__), Path(__file__).with_name('desk_cameras.py'), ROOT / 'PROTOCOL.md']:
        report['protocols'][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    for name, panel in PANELS.items():
        groups = {t[0]: grade(t, panel) for t in tracks if t[1] is not None}
        report['results'][name] = dict(groups=groups, summary=summarize(groups, panel.spin == 'still'))
    return report


def report_text(report):
    # Preserve one compact line per history and deadline.
    def lines(node, depth):
        if not isinstance(node, dict) or depth == 5:
            return json.dumps(node, sort_keys=True)
        pad = '  ' * depth
        content = [pad + '  ' + json.dumps(str(k)) + ': ' + lines(v, depth + 1)
                   for k, v in node.items()]
        return '{\n' + ',\n'.join(content) + '\n' + pad + '}'
    return lines(report, 0)


if __name__ == '__main__':
    print(report_text(run()))
