"""CL812. Compare two fingertip edge measurements on identical public frames."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time
from unittest.mock import patch

from . import identity_gap, scene_vertical as scene, separation

ROOT = Path('artifacts/cl812_chroma_flank')
PIN = '1c1e565fcd71616b8672b2dd05ce8a690b96157b'
POSITIVE = ('drop', 'retreat')
NEGATIVE = ('carry', 'gravity', 'hidden', 'vanish', 'cover', 'near')
SEEDS = (81201, 81202)
SIM = scene.sim


class Chroma(separation.Flank):
    def strip(self, image, a, b):
        line = super().strip(image, a, b)
        return None if line is None else line-line.mean(axis=1, keepdims=True)


class Guard:
    """Record evidence at reads. The underlying permission logic is unchanged."""
    def __init__(self, strip):
        self.strip = strip
        self.guard = identity_gap.Identity()
        self.locks = 0
        self.lock = None
        self.candidates = []
        self.at = None

    def observe(self, row, wrist, now):
        gap = self.guard.gap
        old = gap.lock
        with patch.object(separation, 'Flank', self.strip):
            note = self.guard.observe(row, wrist, now)
        if gap.lock is not old:
            self.locks += 1
            self.lock = dict(read=now, valid=[bool(t.valid) for t in gap.tips],
                             contrast=[float(t.contrast) if hasattr(t, 'contrast') else None for t in gap.tips])
        if note['evidence']:
            self.candidates.append(note)
        if note['verified'] and self.at is None:
            self.at = now
        return note

    def record(self):
        return dict(at=self.at, locks=self.locks, last_lock=self.lock, candidates=self.candidates)


class Pair:
    def __init__(self):
        self.original = Guard(separation.Flank)
        self.chroma = Guard(Chroma)
        self.count = 0

    def observe(self, row, wrist, now):
        a = self.original.observe(row, wrist, now)
        b = self.chroma.observe(row, wrist, now)
        self.count += 1
        return a, b

    def record(self):
        return dict(original=self.original.record(), chroma=self.chroma.record(), frames=self.count)


def prefix(r, case, model):
    key, level, angle, j, camera, room = case
    assert (key['seed'], level, angle, j) == (r['seed'], r['level'], r['angle'], r['offer'])
    onset = next((t['i'] for t in r['trace'] if t['started']), None)
    prep = r['prefix']
    assert all(t['issued'] == [0]*5 for t in r['trace'] if onset is None or t['i'] < onset)
    with scene.view(camera, room), scene.ready.prepared(angle, level, prep):
        rig, sensor = SIM.motor.prior.rig_for(r['mode'], r['flex'])
        world = SIM.play.desk.World(rig, r['seed'], 'drop')
        world.flex.omega *= 1.27 if r['swap'] else 1.
        stream = separation.Images(rig, sensor, r['seed'], model)
        pair = Pair()
        records = iter(r['detections'])
        last = 59 if onset is None else onset
        for i in range(-15, last+1):
            for row, wrist in stream.read(i/30, world.sample):
                gate, _ = pair.observe(row, wrist, i/30)
                seen = dict(gate=gate, wrist=wrist, ball=row['ball'], face=row['face'])
                assert json.loads(json.dumps(seen)) == next(records)
            if i != last:
                world.advance(i, prep['prep'][-1]['steps'])
        assert pair.original.at == (None if onset is None else onset/30)
        assert pair.count == sum(d['gate']['read'] <= last/30 for d in r['detections'])
        return dict(seed=r['seed'], kind='drop' if level else 'carry', mode=r['mode'], last=last,
                    deadline=r['contacts'][0]['time'] if r['contacts'] else None, **pair.record())


def challenge(seed, color, gray, kind, model):
    """Only the renderer receives scene, color and motion assignments."""
    import numpy as np
    optics = scene.OPTICS
    wall, polygon = scene.wall, optics.polygon
    camera = SEEDS.index(seed)
    mode = ('roll', 'slow')[camera]

    def backdrop(lens, room):
        base = wall(lens, room)
        if not color:
            return base
        return np.stack((base[:, :, 0], wall(lens, room+1)[:, :, 1], wall(lens, room+2)[:, :, 2]), axis=2)

    def paint_polygon(image, points, rgb):
        if gray and rgb == (108, 126, 154):
            rgb = (129, 129, 129)
        polygon(image, points, rgb)

    offer = identity_gap.Combined(seed, kind)
    with scene.view(camera, 8120+camera*3), patch.object(scene, 'wall', backdrop), \
            patch.object(optics, 'polygon', paint_polygon), patch.object(optics, 'paint', offer.paint(optics.paint)):
        rig, sensor = SIM.motor.prior.rig_for(mode, True)
        offer.rig = rig
        stream = separation.Images(rig, sensor, seed, model)
        pair = Pair()
        for i in range(-15, 15):
            for row, wrist in stream.read(i/30, offer.sample, offer.overlay):
                pair.observe(row, wrist, i/30)
        return dict(seed=seed, mode=mode, kind=kind, color=color, gray=gray,
                    deadline=float(offer.arrival) if kind in POSITIVE else None, **pair.record())


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = SIM.play.desk.residual.fit(SIM.play.desk.residual.pairs()[:4], False)
    hashes = {}
    if type(job) == int:
        path = scene.path(job)
        raw = path.read_bytes()
        expected = json.loads(subprocess.check_output(['git', 'show', f'{PIN}:{scene.ROOT}/results.json']))
        hashes[str(path)] = sha256(raw).hexdigest()
        if hashes[str(path)] != expected['hashes'][str(path)]:
            raise ValueError(f'Changed archive {path}')
        data = json.loads(gzip.decompress(raw))
        rows = [prefix(r, case, model) for r, case in zip(data, scene.cases(job), strict=True)]
    else:
        rows = [challenge(*job, kind, model) for kind in POSITIVE+NEGATIVE]
    cost = process_time()-start
    print(job, sum(r['frames'] for r in rows), cost, flush=True)
    return rows, cost, hashes


def main():
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2))
    workers = parser.parse_args().workers
    start, wall = process_time(), perf_counter()
    jobs = list(range(4)) + [(seed, c, g) for seed in SEEDS for c in (False, True) for g in (False, True)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(generate, jobs))
    result = dict(pin=PIN, hashes={k:v for _, _, d in parts for k, v in d.items()},
                  archive=[r for data, _, _ in parts[:4] for r in data],
                  fresh=[r for data, _, _ in parts[4:] for r in data])
    raw = (json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n').encode()
    (ROOT/'receipts.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    print('CPU', sum(x[1] for x in parts)+process_time()-start, 'wall', perf_counter()-wall)


if __name__ == '__main__':
    main()
