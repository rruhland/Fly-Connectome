"""Compare two wrist views of the same archived MuJoCo trajectories, offline."""

import argparse
from collections import Counter
from contextlib import closing
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


ROOT = Path('artifacts/cl004_compact_view')
VARIANTS = ('extended', 'compact')


def compact_axes(forward, up_reference):
    forward = np.array(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up_reference)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(right, forward), -forward))


def project_ball(position, radius, width, height, focal):
    """Project a sphere under a centered, rectilinear pinhole camera."""
    x, y, z = position
    if z <= radius:
        return None, None, False
    offset = np.array([x, y])
    image_center = np.array([width, height]) / 2
    center = image_center + focal * offset / z
    denom = z * z - radius * radius
    minor = focal * radius / np.sqrt(denom)
    major = minor * np.sqrt(1 + offset @ offset / denom)
    silhouette_center = image_center + focal * offset * z / denom
    extents = minor * np.sqrt(1 + offset**2 / denom)
    full = np.all(silhouette_center - extents >= 0) and np.all(
        silhouette_center + extents < (width, height)
    )
    return center, float(np.pi * major * minor), bool(full)


def frame_metrics(ball_mask, geom_ids, sight, projection, geom_name):
    center, area, full = projection
    height, width = ball_mask.shape
    in_frame = center is not None and np.all(center >= 0) and np.all(center < (width, height))
    center_visible = False
    occluder = None
    projected_xy = None if center is None else center.tolist()
    if in_frame:
        x, y = center.astype(int)
        center_visible = bool(ball_mask[y, x])
        if not center_visible:
            occluder = geom_name(int(geom_ids[y, x]))
    accepted = sight is not None and sight.area >= 12 and not sight.clipped
    detected = False
    if accepted:
        x, y = np.rint(sight.center).astype(int)
        detected = bool(ball_mask[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].any())
    pixels = int(ball_mask.sum())
    return dict(projected_xy=projected_xy, in_frame=bool(in_frame), full=full,
                visible_center=center_visible, center_occluder=occluder, ball_pixels=pixels,
                silhouette_fraction=pixels / area if full else None,
                detected=detected, other_detection=bool(accepted and not detected))


class WristViews:
    def __init__(self, mj, arena, protocol, detector):
        self.mj = mj
        self.arena = arena
        self.detector = detector
        self.model, self.data = arena.model, arena.data
        self.camera = self.model.camera('tt19_wrist')
        self.gripper = self.data.body('learner_gripper')
        self.ball = self.model.geom('ball')
        self.ball_position = self.data.geom(self.ball.id).xpos
        self.width, self.height = protocol['resolution']
        fov = protocol['vertical_fov_deg']
        assert np.isclose(self.camera.fovy[0], fov)
        self.focal = self.height / (2 * np.tan(np.deg2rad(fov) / 2))
        self.aperture = protocol['compact_aperture_m']
        self.axes = compact_axes(protocol['compact_forward'], protocol['compact_up_reference'])
        mount = self.model.body('learner_wrist_camera_mount').id
        holder = self.model.body('learner_wrist_camera').id
        foot = self.model.geom('tt29_camera_foot').id
        self.hidden = np.flatnonzero(np.isin(self.model.geom_bodyid, (mount, holder)))
        self.hidden = self.hidden[self.hidden != foot]
        assert self.hidden.size
        self.hidden_group = next(group for group in range(5, -1, -1)
                                 if group not in self.model.geom_group)
        self.renderer = arena._view_renderer()
        self.options = {key: mj.MjvOption() for key in VARIANTS}
        self.options['compact'].geomgroup[self.hidden_group] = 0

    def geom_name(self, geom):
        if geom < 0:
            return None
        return self.model.geom(geom).name or self.model.body(self.model.geom_bodyid[geom]).name

    def capture(self, role, native=None):
        self.renderer.update_scene(self.data, camera=self.camera.id, scene_option=self.options[role])
        self.renderer.scene.flags[self.mj.mjtRndFlag.mjRND_SHADOW] = 0
        self.renderer.scene.flags[self.mj.mjtRndFlag.mjRND_REFLECTION] = 0
        image = self.renderer.render()
        if native is not None:
            np.testing.assert_array_equal(image, native)
        sight = self.detector(image)
        self.renderer.enable_segmentation_rendering()
        try:
            segmentation = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        geom_ids = np.where(segmentation[:, :, 1] == self.mj.mjtObj.mjOBJ_GEOM, segmentation[:, :, 0], -1)
        camera = self.data.camera(self.camera.id)
        local = camera.xmat.reshape(3, 3).T @ (self.ball_position - camera.xpos)
        projection = project_ball(local * (1, -1, -1), self.ball.size[0],
                                  self.width, self.height, self.focal)
        return frame_metrics(geom_ids == self.ball.id, geom_ids, sight, projection, self.geom_name)

    def sample(self, tick):
        native = self.arena.render_wrist() if tick == 0 else None
        self.arena._color_roles()
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)
        extended = self.capture('extended', native)
        camera = self.data.camera(self.camera.id)
        frame = self.gripper.xmat.reshape(3, 3)
        position, axes = camera.xpos.copy(), camera.xmat.copy()
        groups = self.model.geom_group[self.hidden].copy()
        try:
            camera.xpos[:] = self.gripper.xpos + frame @ self.aperture
            camera.xmat[:] = (frame @ self.axes).ravel()
            self.model.geom_group[self.hidden] = self.hidden_group
            compact = self.capture('compact')
        finally:
            camera.xpos[:], camera.xmat[:] = position, axes
            self.model.geom_group[self.hidden] = groups
        return dict(tick=tick, ball_m=self.ball_position.tolist(), extended=extended, compact=compact)


def sample_ticks(spec):
    samples = range(0, 1 + max(end for _, end in spec['windows'].values()), spec['sample_stride'])
    return set(samples)


def run_table(replay, mj, detector, camera, source, spec, core):
    point = source['points'][spec['point']]
    assert point['card']['id'] == spec['launch']
    ticks = sample_ticks(spec)
    rows = []
    with replay.table_world('wrist', core) as (arena, _):
        views = WristViews(mj, arena, camera, detector)
        arena.launch(point['shot'], card=point['card'])
        arena.partner.reset(seed=point['card']['seed'])
        for tick, command in enumerate(point['actions']):
            if tick in ticks:
                rows.append(views.sample(tick))
            end, cap, _ = replay.H.C.O.advance(arena, command)
            assert not cap and end == (tick + 1 == len(point['actions']))
        assert replay.digest_json(arena.events) == replay.digest_json(point['events'])
        assert replay.digest_json(arena.point_placements()) == point['placements']
    first = next(event for event in point['events'] if event['kind'] == 'legal_return'
                 and event['time'] == point['counted_times'][0])
    return rows, dict(commands=len(point['actions']), first_scored_return_tick=first['step'],
                      archived_counted_returns=len(point['counted_times']))


def run_bounce(study, mj, detector, camera, source, spec):
    trial = source['trial']
    assert trial['seed'] == spec['seed'] and trial['view'] == 'wrist'
    ticks = sample_ticks(spec)
    experiment = study.E
    rows = []
    with (experiment.J.G.longer_neck(),
          patch.object(experiment.B.board, 'drawing', experiment.H.B.drawing),
          experiment.B.board.builder(experiment.B.SPEC),
          patch.object(experiment.D, 'PROFILES', study.PROFILES),
          closing(experiment.D.make_world('AM', view='wrist')) as world):
        views = WristViews(mj, world.arena, camera, detector)
        world.reset(trial['seed'])
        for tick, command in enumerate(trial['actions']):
            if tick in ticks:
                rows.append(views.sample(tick))
            assert not world.step(command) or tick + 1 == trial['ticks']
        actual = world.record()
        assert all(actual[key] == trial[key] for key in actual.keys() - {'observed', 'rgb_sha256', 'view'})
    first = next(event for event in trial['events'] if event['kind'] == 'contact')
    awards = [event for event in trial['events'] if event['kind'] == 'bounce']
    return rows, dict(commands=trial['ticks'], archived_counted_flights=trial['score'],
                      first_contact_tick=first['step'], third_award_tick=awards[2]['step'])


def summarize_window(rows):
    output = {}
    for role in VARIANTS:
        detections = [row[role]['detected'] for row in rows]
        gap = longest = 0
        for detected in detections:
            gap = 0 if detected else gap + 1
            longest = max(gap, longest)
        fractions = [row[role]['silhouette_fraction'] for row in rows if row[role]['full']]
        occluders = Counter(row[role]['center_occluder'] for row in rows if row[role]['center_occluder'])
        output[role] = dict(in_frame=sum(row[role]['in_frame'] for row in rows),
                            any_pixels=sum(bool(row[role]['ball_pixels']) for row in rows),
                            visible_center=sum(row[role]['visible_center'] for row in rows),
                            detections=sum(detections), longest_detection_gap=longest,
                            other_detections=sum(row[role]['other_detection'] for row in rows),
                            fully_framed=len(fractions),
                            median_silhouette_fraction=float(np.median(fractions)) if fractions else None,
                            center_occluders=occluders)
    pairs = [(row['extended']['detected'], row['compact']['detected']) for row in rows]
    return dict(frames=len(rows), compact_gains=pairs.count((False, True)),
                compact_losses=pairs.count((True, False)), **output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, required=True)
    args = parser.parse_args()
    sys.setrecursionlimit(5000)
    import mujoco
    from scripts.experimental import so101_replay_capture as replay, tt2380_wrist_timing as study
    from scripts.experimental.tt29_fast_camera import native_ball_pixels

    contract = (ROOT / 'protocol.json').read_bytes()
    protocol = json.loads(contract)
    evidence = dict(protocol_sha256=sha256(contract).hexdigest(), mujoco=mujoco.__version__, sources={})
    for name, spec in protocol['sources'].items():
        content = Path(spec['path']).read_bytes()
        assert sha256(content).hexdigest() == spec['sha256']
        source = json.loads(gzip.decompress(content))
        inputs = mujoco, native_ball_pixels, protocol['camera'], source, spec
        if name == 'table':
            rows, check = run_table(replay, *inputs, args.core)
        else:
            rows, check = run_bounce(study, *inputs)
        windows = {label: summarize_window([row for row in rows if lo <= row['tick'] <= hi])
                   for label, (lo, hi) in spec['windows'].items()}
        evidence['sources'][name] = dict(replay=check, windows=windows, frames=rows)
        print(name, json.dumps(windows), flush=True)
    (ROOT / 'results.json').write_text(json.dumps(evidence, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
