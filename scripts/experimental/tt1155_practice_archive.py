"""Collect public movement examples from distinct historical wide practice points."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

from . import tt1132_practice_axes as optics

ROOT = Path('artifacts/tt1155_practice_archive')
PUBLIC = ROOT / 'observations.npz'
MOTORS = ROOT / 'drives.npy'
SUMMARY = ROOT / 'summary.json'
STANDARD = Path('artifacts/tt1014_gate/optical.npy')
CUTOFF = Path('artifacts/tt988_public_support/summary.json')
TRAIN = Path('artifacts/tt1005_stroke_observations/successes.npz')
# Exactly one historical controller per assignment. TT859's last twelve assignments
# reappear in TT962, so retain only its first six. Log even points with no delivery.
SOURCES = [
    (856, 'point', 0, 12, 'mixed'), (873, 'game', 0, 12, 'mixed'),
    (919, 'combined', 12, 24, 'mixed'), (934, 'early', 12, 24, 'mixed'),
    (957, 'early', 0, 24, 'mixed'),
    (859, 'carry', 0, 6, 'left'), (864, 'carry', 0, 12, 'left'),
    (874, 'carry', 0, 12, 'right'), (894, 'trio', 0, 12, 'right'),
    (962, 'early', 12, 24, 'low'),
]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def pins(paths):
    return {str(Path(f).resolve().relative_to(Path.cwd())): digest(f) for f in paths}


def load(path):
    return optics.read(Path(path))


def write(path, record):
    data = json.dumps(record, separators=(',', ':'), allow_nan=False).encode() + b'\n'
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)


def finger(shot):
    # Identity of the measured physical launch is for provenance and splitting only.
    core = {k: float(v) for k, v in shot.items() if k != 'id'}
    assert len(core) == 9
    return sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def drive(gain, window, actions):
    """Encode a variable length successful movement with TT1105's feedback convention."""
    tape = np.zeros((32, 5))
    ticks = window['ticks']
    for j, obs in enumerate(ticks[6:38]):
        q = np.asarray(obs['q'][:5])
        state = np.r_[q, q-ticks[5+j]['q'][:5], obs['ref'][:5]-q]
        tape[j] = np.asarray(actions[window['t']+6+j][:5]) + gain @ state
    return tape


def harvest():
    ROOT.mkdir(exist_ok=True)
    with np.load(TRAIN) as f:
        gain = f['gain']
    radius = load(CUTOFF)['report']['6-6']['standard']['cutoff']
    files = [Path(__file__), Path(optics.__file__), STANDARD, CUTOFF, TRAIN]
    points, rows, raw, movements = [], [], [], []
    ids, fingerprints = set(), set()
    for study, role, lo, hi, schedule in SOURCES:
        directory, = ROOT.parent.glob(f'tt{study}_*')
        for index in range(lo, hi):
            source = directory / f'{role}-{index:02}.json.gz'
            record = load(source)
            files.append(source)
            for j, point in enumerate(record.get('points', [record.get('point')])):
                fp = finger(point['shot'])
                launch = point['shot']['id']
                assert launch == point['card']['id'] and launch not in ids and fp not in fingerprints
                ids.add(launch)
                fingerprints.add(fp)
                episode = len(points)
                points.append(dict(source=str(source), point=j, schedule=schedule,
                                   launch=launch, fingerprint=fp, n=len(point['windows'])))
                for leg, (w, award) in enumerate(zip(point['windows'], point['credit'], strict=True)):
                    # Only observed movement history and public awards enter the bank.
                    assert len(w['ticks']) > 6 and w['ticks'][6]['x'] is not None
                    x = w['ticks'][6]['x']
                    assert np.isfinite(x).all() and x[4] < -.85
                    raw.append(x)
                    rows.append((episode, leg, award['legal']))
                    movements.append(drive(gain, w, point['actions']) if award['legal'] else np.zeros((32,5)))
    episode, leg, outcome = np.array(rows).T
    paid = outcome.astype(bool)
    optical = optics.views(np.asarray(raw))
    standard = np.load(STANDARD)
    dist = cKDTree(standard).query(optical, k=5)[0][:, -1]
    unique = np.unique(optical, axis=0)
    assert len(unique) == len(rows)
    np.savez_compressed(PUBLIC, episode=episode, leg=leg, paid=paid, key=optical, distance=dist)
    np.save(MOTORS, np.stack(movements))
    stats = {}
    for label in ['mixed','left','right','low','all']:
        keep = np.array([label == 'all' or pt['schedule']==label for pt in points])
        mask = keep[episode]
        rare = mask & (dist > radius)
        stats[label] = dict(launches=int(keep.sum()), delivered=int(mask.sum()),
                            paid=int(sum(mask & paid)), unusual=int(rare.sum()),
                            unusual_paid=int(sum(rare & paid)),
                            with_paid=len(set(episode[mask & paid])),
                            with_unusual_paid=len(set(episode[rare & paid])))
    report = dict(pins=pins(files), archive=pins([PUBLIC, MOTORS]), radius=radius, stats=stats,
                  assignments=sum(hi-lo for _,_,lo,hi,_ in SOURCES), points=points,
                  cpu=process_time(), method='Earlier TT817 mixed and targeted native practice. '
                  'Distinct measured launch IDs and nine-component launch fingerprints. '
                  'One published optical cue at +6 and eventual public outcome per legal '
                  'delivery. No learner access to physical state or source identity. '
                  'Separate drive file for the signed encoder responses on actual wins.')
    write(SUMMARY, report)
    print(stats, report['cpu'])


if __name__ == '__main__':
    harvest()
