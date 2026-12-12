"""Measure spin in archived TT1286 replies and pinned human Ace shots."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import mujoco
import numpy as np

from . import tt1220_clamp_guard as clamp, tt1286_court_games as panel
from . import tt273_cell_opponent as courts, tt29_partner as plant
from .tt25_recorded_flight import HELD, SHA256, vector
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1315_spin_audit')
AXES = ('topspin', 'longitudinal_spin', 'sidespin')
VARIANTS = ('recorded', 'no_initial_spin', 'no_initial_sidespin', 'no_magnus')
COMMON_SPEED_MPS = (4., 7.)


def quantiles(values):
    return np.quantile(values, [.1, .5, .9], axis=0).tolist()


def frame(velocity):
    """Rows are the positive topspin, along-flight and up axes."""
    heading = np.array([*velocity[:2], 0.])
    heading /= np.linalg.norm(heading)
    up = np.array([0., 0., 1.])
    return np.array([np.cross(up, heading), heading, up])


def stats(strokes):
    states = np.asarray(strokes)
    spins = np.array([frame(v) @ w for v, w in states])
    top, _, side = spins.T
    return dict(n=len(states), speed_mps=quantiles(np.linalg.norm(states[:, 0], axis=1)),
                spin_rad_s=quantiles(np.linalg.norm(spins, axis=1)),
                components_rad_s=dict(zip(AXES, np.asarray(quantiles(spins)).T.tolist(), strict=True)),
                absolute_components_rad_s=dict(zip(AXES, np.asarray(quantiles(abs(spins))).T.tolist(), strict=True)),
                topspin_20_rad_s=int(sum(top >= 20)), backspin_20_rad_s=int(sum(top <= -20)),
                sidespin_20_rad_s=int(sum(abs(side) >= 20)), sidespin_50_rad_s=int(sum(abs(side) >= 50)))


def common_speed(states):
    lo, hi = COMMON_SPEED_MPS
    return stats([s for s in states if lo <= np.linalg.norm(s[0]) <= hi])


def changes(pairs):
    rx = np.array([[(frame(v) @ w) for v, w in pair] for pair in pairs])
    differences = abs(rx[:, 1] - rx[:, 0])
    return dict(n=len(rx), absolute_delta_rad_s=dict(zip(AXES,
                np.asarray(quantiles(differences)).T.tolist(), strict=True)),
                reversal_top_20_rad_s=int(sum((rx[:, 0, 0] * rx[:, 1, 0] < 0)
                                             & np.all(abs(rx[:, :, 0]) >= 20, axis=1))),
                reversal_side_20_rad_s=int(sum((rx[:, 0, 2] * rx[:, 1, 2] < 0)
                                              & np.all(abs(rx[:, :, 2]) >= 20, axis=1))))


def human(path):
    if _hash(path) != SHA256:
        raise ValueError('Unexpected Ace match data revision')
    rallies = defaultdict(list)
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            rally, i = r['rally_id'].rsplit('/event', 1)
            rallies[r['player_id'], rally].append((int(i), r))
    populations = defaultdict(list)
    rebounds = defaultdict(list)
    pairs = defaultdict(list)
    for (player, _), events in rallies.items():
        cohort = 'professional' if player in HELD else 'elite'
        prior = None
        seen_shot = False
        events.sort()
        for (i, r), (j, after) in zip(events, events[1:]):
            if not r['type'].startswith('shot_'):
                continue
            service = not seen_shot
            seen_shot = True
            if r['type'] != 'shot_p2':
                continue
            # Require the next event to be a bounce on the receiving half.
            if service or j != i+1 or after['type'] != 'bounce_p1':
                prior = None
                continue
            state = [vector(r, 'ball_vel_out'), vector(r, 'ball_spin_out')]
            rebound = [vector(after, 'ball_vel_out'), vector(after, 'ball_spin_out')]
            for label in ('all', cohort):
                populations[label].append(state)
                rebounds[label].append(rebound)
                if prior is not None:
                    pairs[label].append((prior, state))
            prior = state
    return {k: dict(departures=stats(v), table_departures=stats(rebounds[k]),
                   common_speed_departures=common_speed(v), changes=changes(pairs[k]))
            for k, v in populations.items()}


def archive():
    root = panel.ROOT
    manifest = _read(root/'prior.json')
    pins = {str(root/'prior.json'): _hash(root/'prior.json')}
    records = []
    for i, digest in enumerate(manifest['files']):
        f = root/f'prior-{i:02}.json.gz'
        if _hash(f) != digest:
            raise ValueError(f'Unexpected archive {f}')
        pins[str(f)] = digest
        game = _read(f)
        for j, point in enumerate(game['points']):
            events = point['events']
            for d in point['placements']['delivered'][1:]:
                leg = d['leg']
                before = d['far_contact']['time']
                bounce = d['near_bounce']['time']
                stop = d['near_contact'] or events[-1]
                far = next(e for e in events if before <= e['time'] < bounce and
                           e.get('collider') == 'rival_racket' and e['kind'] == 'separation')
                table = next(e for e in events if bounce <= e['time'] < stop['time'] and
                             e.get('collider') == 'table' and e['kind'] == 'separation')
                q = point['placements']['requested'][leg]
                family = panel.S.family(point['card'], leg)
                if family == 'original':
                    family = panel.S.low.wings.kind(q['target'])
                records.append(dict(game=i, point=j, leg=leg, launch=point['card']['id'], family=family,
                                    selected=q['selected_sector'], far=far, table=table,
                                    near_bounce=d['near_bounce'], stop=stop, paid=d['near_landed']))
    if len(records) != manifest['coverage']['answered']:
        raise ValueError('Missing earned replies')
    return records, pins


def state(record, source):
    event = record[source]
    return [event['velocity'], event['spin']]


def replay(model, data, clamp_ids, row, mode):
    mujoco.mj_resetData(model, data)
    far = row['far']
    data.qpos[:3] = far['ball']
    data.qvel[:3] = far['velocity']
    data.qvel[3:] = far['spin']
    if mode == 'no_initial_spin':
        data.qvel[3:] = 0.
    if mode == 'no_initial_sidespin':
        data.qvel[5] = 0.
    mujoco.mj_forward(model, data)
    dt = model.opt.timestep
    # End at the recorded final pre-impact step, omitting both rackets.
    steps = round((row['stop']['time'] - far['time']) / dt) - 1
    bounce = bounce_time = None
    obstruction = False
    table = model.geom('table').id
    net = model.geom('net').id
    for _ in range(steps):
        spin = plant._world_spin(data.qvel[3:], data.qpos[3:])
        plant._air(data.xfrc_applied[1], data.qvel[:3], spin)
        if mode == 'no_magnus':
            data.xfrc_applied[1, :3] -= plant.BALL_MASS * plant.LIFT * np.cross(spin, data.qvel[:3])
        mujoco.mj_step(model, data)
        for c in data.contact:
            if c.efc_address < 0:
                continue
            if set(c.geom) & (clamp_ids | {net}):
                obstruction = True
            if bounce is None and table in c.geom and abs(c.frame[2]) > .55:
                bounce = c.pos.copy()
                bounce_time = float(data.time)
    return dict(endpoint=data.qpos[:3].tolist(), velocity=data.qvel[:3].tolist(),
                bounce=None if bounce is None else bounce.tolist(), bounce_s=bounce_time,
                net_or_clamp=obstruction)


def differences(rows, mode):
    fields = defaultdict(list)
    for row in rows:
        baseline, altered = (row['replay'][k] for k in ('recorded', mode))
        endpoints = np.subtract(altered['endpoint'], baseline['endpoint'])
        fields['endpoint_distance_cm'].append(100*np.linalg.norm(endpoints))
        fields['endpoint_lateral_cm'].append(100*abs(endpoints[0]))
        fields['endpoint_height_cm'].append(100*abs(endpoints[2]))
        if baseline['bounce'] and altered['bounce']:
            bounces = np.subtract(altered['bounce'], baseline['bounce'])
            fields['bounce_distance_cm'].append(100*np.linalg.norm(bounces[:2]))
            fields['bounce_lateral_cm'].append(100*abs(bounces[0]))
            fields['bounce_time_ms'].append(1000*abs(altered['bounce_s']-baseline['bounce_s']))
    return dict(**{k: quantiles(v) for k, v in fields.items()},
                bounces=sum(row['replay'][mode]['bounce'] is not None for row in rows),
                net_or_clamp=sum(row['replay'][mode]['net_or_clamp'] for row in rows))


def run(source):
    rows, pins = archive()
    arena = courts.arena()
    model, clamp_ids = clamp.stationary_model(arena)
    data = mujoco.MjData(model)
    endpoint_errors = []
    for row in rows:
        row['replay'] = {k: replay(model, data, clamp_ids, row, k) for k in VARIANTS}
        native = row['replay']['recorded']
        preimpact = np.subtract(row['stop']['ball'], model.opt.timestep * np.asarray(row['stop']['velocity']))
        endpoint_errors.append(np.linalg.norm(preimpact - native['endpoint']))
    if max(endpoint_errors) > 1e-7:
        raise ValueError(f'Isolated model failed archived endpoint check: {max(endpoint_errors)} m')
    pairs = [(state(a, 'far'), state(b, 'far')) for a, b in zip(rows, rows[1:])
             if (a['game'], a['point']) == (b['game'], b['point']) and a['leg']+1 == b['leg']]
    groups = sorted({r['family'] for r in rows})
    departures = [state(r, 'far') for r in rows]
    observations = dict(departures=stats(departures), common_speed_departures=common_speed(departures),
                        table_departures=stats([state(r, 'table') for r in rows]),
                        changes=changes(pairs),
                        by_family={k: stats([state(r, 'far') for r in rows if r['family'] == k]) for k in groups})
    report = dict(replies=observations, human=human(source), common_speed_mps=COMMON_SPEED_MPS,
                  spin_ablation={k: differences(rows, k) for k in VARIANTS[1:]},
                  max_endpoint_error_m=float(max(endpoint_errors)),
                  ace_data_sha256=SHA256, tapes=pins, script=_hash(Path(__file__)))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json', report)
    print(report['replies']['departures'])
    print(report['human']['all'])
    print(report['spin_ablation'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ace_match_csv', type=Path)
    run(parser.parse_args().ace_match_csv)
