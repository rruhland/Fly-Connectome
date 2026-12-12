"""Fit the TT1900 wrist orientation from an RGB target on the table."""
from colorsys import hsv_to_rgb
from pathlib import Path
import sys
from unittest.mock import patch
from xml.etree.ElementTree import SubElement

import numpy as np

from . import tt1900_wrist_priors as baseline
from . import tt1901_wrist_audit as audit
from .tt18_view import ImageColors, Landmark
from .tt29_vision import Sighting
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1960_wrist_registration')
P, A = baseline.P, baseline.A
RADIUS = .025
TARGET = (
    Landmark((-.47, -1.22, 1.045), .19),
    Landmark((-.10, -1.28, 1.010), .28),
    Landmark((.43, -1.21, .955), .34),
    Landmark((-.40, -.96, .940), .43),
    Landmark((.07, -.91, 1.080), .52),
    Landmark((.47, -.92, 1.090), .66),
    Landmark((.23, -.72, .935), .79),
    Landmark((-.31, -.79, 1.105), .94),
)
VIEWS = (0, 2, 4, 6, 8, 10, 12)
FIT_VIEWS = (0, 2, 4, 6)


def target_drawing(document, spec, fovy):
    """Put colored spheres on removable pegs in the court reference frame."""
    document = P.H.B.drawing(document, spec, fovy)
    asset = document.find('asset')
    world = document.find('worldbody')
    vector = P.B.board.V
    for i, mark in enumerate(TARGET):
        x, y, z = mark.position
        name = f'tt1960_target_{i}'
        rgba = vector((*hsv_to_rgb(mark.hue, .98, .83), 1))
        SubElement(asset, 'material', name=name, rgba=rgba, emission='.8', specular='0')
        SubElement(world, 'geom', name=name, type='sphere', pos=vector(mark.position),
                   size=str(RADIUS), material=name, contype='0', conaffinity='0')
        SubElement(world, 'geom', name=f'{name}_peg', type='capsule',
                   fromto=vector((x, y, .76, x, y, z)), size='.003',
                   rgba='.1 .1 .1 1', contype='0', conaffinity='0')
    return document


def observe(frame):
    colors = ImageColors(frame)
    for marker in TARGET:
        blobs = tuple(colors.components(marker.hue, tolerance=.018, minimum_chroma=105,
                                        min_area=8, max_span=45))
        if len(blobs) == 1:
            xy = blobs[0].pixels
            span = np.ptp(xy, axis=0) + 1
            if min(span) / max(span) >= .42 and len(xy) / np.prod(span) >= .50:
                yield marker.position, Sighting(xy.mean(axis=0), np.sqrt(len(xy) / np.pi),
                                                False, len(xy))


def unit(rows):
    return rows / np.linalg.norm(rows, axis=-1, keepdims=True)


def fit(nominal, samples):
    """Solve observed-to-surveyed rays by one proper orthogonal alignment."""
    pairs = []
    positions = set()
    for q, points in samples:
        view = nominal.at(q)
        for position, sight in points:
            positions.add(tuple(position))
            uv = P.J.E.center(view, sight)
            pairs.append((view.ray(uv) @ view.rotation.T,
                          (position - view.eye) @ view.rotation.T))
    if len(pairs) < 6 or len(positions) < 4:
        raise ValueError('Too few distinct RGB targets for registration')
    observed, expected = unit(np.array(pairs)).transpose(1, 0, 2)
    u, singular, v = np.linalg.svd(expected.T @ observed)
    if singular[1] < .03 * singular[0]:
        raise ValueError('RGB targets span too little angle')
    u[:, -1] *= np.linalg.det(u @ v)
    return dict(rotation=(u @ v).tolist(), count=len(pairs), rows=[])


def rms_pixels(nominal, checkpoint, samples):
    errors = []
    memory = P.J.E.Registration(checkpoint)
    for q, points in samples:
        camera = memory.at(nominal.at(q))
        for position, sight in points:
            uv = P.J.E.center(camera, sight)
            projected = camera.project(position)
            if projected[2] <= 0:
                raise ValueError('A detected target projects behind the camera')
            errors.append(np.linalg.norm(projected[:2] - uv))
    return float(np.sqrt(np.mean(np.square(errors))))


def record_wrist(core):
    baseline.check()
    with (P.J.G.longer_neck(), patch.object(P.B.board, 'drawing', target_drawing),
          P.B.env(core) as (venue, hardware)):
        assert hardware == _read(P.H.pilot.ROOT / 'summary.json')['hardware']
        arena, _, _, rig, _, _ = venue
        nominal = P.H.initial(rig.wrist)
        arena.reset(render=False)
        frames, encoders = [], []
        command = np.zeros(arena.action_size)
        command[:3] = (.17, .08, .10)
        command[4] = -.12
        for tick in range(VIEWS[-1] + 1):
            if tick in VIEWS:
                frames.append(arena.render_wrist())
                encoders.append(arena.joints.copy())
            if tick < VIEWS[-1]:
                _, _, terminated, truncated, _ = arena.step(command, render=False)
                assert not (terminated or truncated)
        ROOT.mkdir(exist_ok=True)
        np.savez_compressed(ROOT / 'wrist.npz', rgb=frames, encoders=encoders, ticks=VIEWS)
        _write(ROOT / 'survey.json', baseline.survey(nominal))
        out = calibrate()
        q = encoders[0]
        out['evaluation_only_angle_deg'] = {
            name: P.H.C.grade_error(P.J.E.Registration(value), rig, nominal, q)
            for name, value in (('wrist', out['checkpoint']), ('rough', None),
                                ('stereo', _read(P.J.FIT)))}
        _write(ROOT / 'calibration.json', out)
        print(out, flush=True)


def calibrate():
    """The fit reads three public inputs: RGB, encoders, and known apparatus."""
    nominal = audit.survey(_read(ROOT / 'survey.json'))
    with np.load(ROOT / 'wrist.npz') as packet:
        assert tuple(packet['ticks']) == VIEWS
        samples = {int(t): (q, list(observe(frame))) for t, q, frame in
                   zip(packet['ticks'], packet['encoders'], packet['rgb'], strict=True)}
    train = [sample for tick, sample in samples.items() if tick in FIT_VIEWS]
    held = [sample for tick, sample in samples.items() if tick not in FIT_VIEWS]
    if sum(len(points) for _, points in held) < 6:
        raise ValueError('Too few held-out observations')
    checkpoint = fit(nominal, train)
    return dict(checkpoint=checkpoint, fit_views=FIT_VIEWS,
                detections={str(t): len(v[1]) for t, v in samples.items()},
                fit_rms_px=rms_pixels(nominal, checkpoint, train),
                held_rms_px=rms_pixels(nominal, checkpoint, held),
                wrist_sha256=_hash(ROOT / 'wrist.npz'),
                survey_sha256=_hash(ROOT / 'survey.json'),
                target=[dict(position=m.position, hue=m.hue, radius=RADIUS) for m in TARGET])


def run(core=3):
    p = baseline.check()
    record_wrist(core)
    frozen = calibrate()['checkpoint']
    saved = _read(ROOT / 'calibration.json')
    assert frozen == saved['checkpoint']
    nominal = audit.survey(_read(ROOT / 'survey.json'))
    rows = []
    with (P.J.G.longer_neck(), patch.object(P.B.board, 'drawing', P.H.B.drawing),
          P.B.board.builder(P.B.SPEC), patch.object(P.D, 'PROFILES', baseline.PROFILES)):
        guard = P.J.audit.drops.audit_cad()
        for seed, key in baseline.JOBS:
            w = P.D.make_world(key, view='wrist')
            try:
                w.arena.model.camera(P.B.WRIST_CAMERA).fovy[0] = P.B.FOV
                player = baseline.Actor(nominal, w.limits, frozen, p['transfer'])
                state = player.bounce.state()
                assert player.bounce.trials == 0
                trial, rgb = A.drop(w, player, seed, p['cap'])
                assert state == player.bounce.state()
                assert frozen == player.calibration.checkpoint()
                proof = P.D.check_drop(trial, guard)
                tape = dict(trial=trial, rgb=rgb, proof=proof, history=player.history,
                            state=state, survey=baseline.survey(nominal),
                            limits=[u.tolist() for u in w.limits])
                full, full_row = audit.sample(baseline, p, seed, key, 'full')
                rough, rough_row = audit.sample(baseline, p, seed, key, 'omit_camera')
                assert full['state'] == rough['state'] == state
                first_difference = audit.compare(full, tape)
                audit.compare(rough, tape)
                awards = [event for event in trial['events'] if event['kind'] == 'bounce']
                assert [e['index'] for e in awards] == list(range(1, trial['score'] + 1))
                assert [e['index'] for e in awards] == [i for i, _ in proof['verified']]
                path = ROOT / f'{key}-wrist.json.gz'
                _write(path, tape)
                row = dict(profile=key, seed=seed, wrist_score=trial['score'], ticks=trial['ticks'],
                           terminal=trial['reason'], stereo_score=full_row['count'],
                           rough_score=rough_row['count'], first_difference=first_difference,
                           wrist_rises_mm=[event['rise'] * 1000 for event in awards],
                           stereo_first_rise_mm=full_row['rise_mm'][0],
                           minimum_blade_gripper_gap_m=proof['gap'],
                           within_drop_corrections=len(player.bounce.updates),
                           tape_sha256=_hash(path))
                rows.append(row)
                print(row, flush=True)
            finally:
                w.close()
    _write(ROOT / 'summary.json', dict(calibration_sha256=_hash(ROOT / 'calibration.json'),
                                      source_sha256=_hash(Path(__file__)),
                                      baseline_protocol_sha256=_hash(baseline.PLAN), runs=rows))


if __name__ == '__main__':
    run()
