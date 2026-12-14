"""Grade a frame-derived event proxy on archived TT2256 wrist observations."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import correlate1d


ROOT = Path('artifacts/cl009_event_visibility')
LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def log_luma(rgb, epsilon):
    return np.log(rgb @ LUMA + epsilon)


def brighten(rgb, gain):
    return np.rint(rgb.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)


def signed_proxy(delta, threshold, centered=False):
    if centered:
        delta = delta - np.median(delta)
    return (delta >= threshold).astype(np.int8) - (delta <= -threshold).astype(np.int8)


def polarity_proposal(events, window):
    """Propose a location from local event polarities with no RGB or geometry."""
    weights = np.ones(window, dtype=np.int32)
    counts = []
    for polarity in (1, -1):
        rows = correlate1d((events == polarity).astype(np.int32), weights, axis=0, mode='constant')
        counts.append(correlate1d(rows, weights, axis=1, mode='constant'))
    balance = np.minimum(*counts)
    strongest = balance.max()
    if not strongest:
        return None
    total = counts[0] + counts[1]
    y, x = np.unravel_index(np.where(balance == strongest, total, -1).argmax(), events.shape)
    return [int(x), int(y)]


def near_ball(proposal, pixels, radius):
    if proposal is None or pixels.size == 0:
        return False
    offsets = pixels - proposal
    return bool(np.any(np.einsum('ij,ij->i', offsets, offsets) <= radius**2))


def grade_events(events, window, ball_union, current_pixels, radius):
    proposal = polarity_proposal(events, window)
    active = events != 0
    return dict(events=int(active.sum()), ball_events=int(np.count_nonzero(active & ball_union)),
                proposal=proposal, hit=near_ball(proposal, current_pixels, radius))


def grade_rgb(rgb, detector, current_pixels, radius):
    sight = detector(rgb)
    proposal = None if sight is None or sight.area < 2 else sight.center.tolist()
    return dict(proposal=proposal, hit=near_ball(proposal, current_pixels, radius))


def compare_pair(previous, current, detector, config):
    before, after = previous['rgb'], current['rgb']
    gained = brighten(after, config['gain_current'])
    bright_repeat = brighten(before, config['gain_current'])
    base = log_luma(before, config['log_epsilon'])
    native = log_luma(after, config['log_epsilon']) - base
    gain = log_luma(gained, config['log_epsilon']) - base
    static_gain = log_luma(bright_repeat, config['log_epsilon']) - base
    cases = dict(native=(native, False), gain=(gain, False), gain_centered=(gain, True),
                 static=(np.zeros_like(native), False), static_gain=(static_gain, False),
                 static_gain_centered=(static_gain, True))
    ball_union = previous['mask'] | current['mask']
    current_pixels = np.argwhere(current['mask'])[:, ::-1]
    no_pixels = np.empty((0, 2), dtype=int)
    no_ball_motion = np.zeros_like(ball_union)
    grades = {}
    for name, (delta, centered) in cases.items():
        static = name.startswith('static')
        events = signed_proxy(delta, config['log_threshold'], centered)
        grades[name] = grade_events(events, config['proposal_window_px'],
                                   no_ball_motion if static else ball_union,
                                   no_pixels if static else current_pixels,
                                   config['match_radius_px'])
    relative = previous['camera_axes'].T @ current['camera_axes']
    angle = np.rad2deg(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    return dict(tick=current['tick'], wrist_rotation_deg=float(angle),
                visible_ball_pixels=len(current_pixels), transition_mask_pixels=int(ball_union.sum()),
                event=grades,
                rgb=dict(native=grade_rgb(after, detector, current_pixels, config['match_radius_px']),
                         gain=grade_rgb(gained, detector, current_pixels, config['match_radius_px'])))


def snapshot(arena, mj, tick, archived_trace):
    rgb = arena.render_wrist()
    renderer = arena._view_renderer()
    renderer.enable_segmentation_rendering()
    try:
        segmented = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    ball_geom = arena.model.geom('ball').id
    mask = (segmented[:, :, 0] == ball_geom) & (segmented[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
    np.testing.assert_array_equal(arena.ball, archived_trace[tick]['evaluation'][:3])
    camera = arena.data.camera('tt19_wrist')
    return dict(tick=tick, rgb=rgb, mask=mask, camera_axes=camera.xmat.reshape(3, 3).copy())


def replay_receive(replay, mj, source, config, detector, core):
    point = source['points'][0]
    touches = [event for event in point['events'] if event['kind'] == 'contact']
    start = next(event['step'] for event in touches if event['side'] == -1)
    end = next(event['step'] for event in touches if event['side'] == 1)
    exposures = range(2 * (start // 2 + 1), end, 2)
    rows = []
    previous = None
    with replay.table_world('wrist', core) as (arena, _):
        arena.launch(point['shot'], card=point['card'])
        arena.partner.reset(seed=point['card']['seed'])
        for tick, command in enumerate(point['actions']):
            if tick == exposures.start - 2 or tick in exposures:
                current = snapshot(arena, mj, tick, point['trace'])
                if previous is not None:
                    rows.append(compare_pair(previous, current, detector, config))
                previous = current
            done, cap, _ = replay.H.C.O.advance(arena, command)
            assert not cap and done == (tick + 1 == len(point['actions']))
        assert replay.digest_json(arena.events) == replay.digest_json(point['events'])
        assert replay.digest_json(arena.point_placements()) == point['placements']
    assert len(rows) == len(exposures)
    return dict(launch=point['card']['id'], commands_verified=len(point['actions']),
                rival_contact=start, arm_contact=end, frames=rows)


def summarize(rows, config):
    events = {}
    for case in rows[0]['event']:
        scores = [row['event'][case] for row in rows]
        count = sum(score['events'] for score in scores)
        ball = sum(score['ball_events'] for score in scores)
        events[case] = dict(events=count, ball_events=ball, fraction_ball=ball / count if count else None,
                            event_density=count / (len(rows) * np.prod(config['size'])),
                            frames_with_support=sum(score['ball_events'] >= config['ball_support_pixels']
                                                    for score in scores),
                            proposals=sum(score['proposal'] is not None for score in scores),
                            hits=sum(score['hit'] for score in scores))
    rgb = {}
    for case in rows[0]['rgb']:
        scores = [row['rgb'][case] for row in rows]
        rgb[case] = dict(proposals=sum(score['proposal'] is not None for score in scores),
                         hits=sum(score['hit'] for score in scores))
    return dict(pairs=len(rows), current_ball_visible=sum(row['visible_ball_pixels'] > 0 for row in rows),
                event=events, rgb=rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, required=True)
    options = parser.parse_args()
    sys.setrecursionlimit(5000)
    import mujoco
    from scripts.experimental import so101_replay_capture as replay
    from scripts.experimental.tt29_fast_camera import native_ball_pixels

    contract = (ROOT / 'protocol.json').read_bytes()
    protocol = json.loads(contract)
    config = protocol['sensor']
    results = dict(protocol_sha256=sha256(contract).hexdigest(), mujoco=mujoco.__version__, replays=[])
    lower, higher = [], []
    for entry in protocol['replays']:
        compressed = Path(entry['path']).read_bytes()
        assert sha256(compressed).hexdigest() == entry['sha256']
        source = json.loads(gzip.decompress(compressed))
        assert source['points'][0]['card']['id'] == entry['launch']
        result = replay_receive(replay, mujoco, source, config, native_ball_pixels, options.core)
        frames = result['frames']
        middle = float(np.median([row['wrist_rotation_deg'] for row in frames]))
        lower.extend(row for row in frames if row['wrist_rotation_deg'] <= middle)
        higher.extend(row for row in frames if row['wrist_rotation_deg'] > middle)
        result.update(summary=summarize(frames, config), median_pair_rotation_deg=middle)
        results['replays'].append(result)
        print('verified', entry['launch'], len(frames), 'pairs', flush=True)
    results.update(overall=summarize(lower + higher, config), lower_motion=summarize(lower, config),
                   higher_motion=summarize(higher, config))
    (ROOT / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
