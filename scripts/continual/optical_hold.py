"""CL852. Observe empty-tool motion on archived pitch commands only."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
from time import process_time

import numpy as np
from . import clock_replication as panel

ROOT = Path('artifacts/cl852_optical_hold')
desk = panel.captures.desk
STEP = 360/4096


def replay(r, stop):
    seq = r['prefix']['prep']+r['trace']
    commands = [t['issued'] for t in seq]
    assert all(t['issued'] == commands[-1] for t in r['trace'] if t['i'] >= stop-1)
    commands += [commands[-1]]*max(0, stop+22-59)
    raw = json.dumps(dict(commands=commands, sign=r['sign'])).encode()
    data = json.loads(subprocess.check_output(['node', 'scripts/continual/optical_hold.cjs'], input=raw))
    steps = data['states']
    assert len(steps) == len(commands)
    assert all(t['measured'] == steps[i]['measured'] for i, t in enumerate(seq))
    assert all(t['steps'] == steps[i]['steps'] for i, t in enumerate(r['prefix']['prep']))
    return steps[30:], data['lever']


def marks(world, rig, sensor, seed, stop, wrist):
    from .desk_marks import black_face
    k = int(wrist)
    stream = desk.optics.Stream(rig, sensor, wrist, seed+k)
    rng = np.random.default_rng(seed+21+k)
    stamp = -.475+rng.uniform(0., .032)
    rows = []

    def sample(t):
        return replace(world.sample(t), ball=None, fingers=None)

    for i in range(-15, stop+22):
        while stamp+(.001 if wrist else .009) <= i/30:
            if i >= stop-20:
                center, shape = black_face(stream.image(stamp, sample))
                mark = None if center is None else [*center, np.sqrt(np.linalg.eigvalsh(shape)[-1])]
                rows.append([stamp-stop/30, (i-stop)/30, mark])
            stamp += (.048 if rng.random() < .088 else .032)
            stream.index += 1
    return rows


def offer(r, stop, carry):
    states, lever = replay(r, stop)
    base, sensor = panel.sim.motor.prior.rig_for(r['mode'], True)
    observed, heights = {}, {}
    with panel.panel.study.ready.prepared(r['angle'], r['level'], r['prefix']):
        world = desk.World(base, r['seed'], 'empty')
        for i, t in enumerate(states, -15):
            world.advance(i, t['steps'])
        ticks = range(-18, 16)
        for blade in (0, 1):
            rig = replace(base, blade_gain=base.blade_gain*blade)
            observed[f's{blade}'] = marks(world, rig, sensor, r['seed'], stop, False)
            heights[f's{blade}'] = [float(rig.face(world.sample((stop+i)/30))[2]*1000) for i in ticks]
            for mount in (0, 1):
                camera = replace(rig, pitch_gain=base.pitch_gain*mount, mount_gain=base.mount_gain*mount)
                observed[f'w{blade}{mount}'] = marks(world, camera, sensor, r['seed'], stop, True)
    pitch = np.array([states[stop+i+15]['measured'][1:4] for i in ticks])
    return dict(seed=r['seed'], stop=stop, carry=carry/1000, age=sensor.age, shutter=sensor.shutter,
                assigned=int(r['flex']), lever=lever, heights=heights, marks=observed,
                counts=np.rint(pitch/STEP).astype(int).tolist(), step=STEP,
                extra=max(0, stop+22-59))


def generate():
    hashes = json.loads((panel.ROOT/'results.json').read_text())['hashes']
    records = []
    for path in [panel.CAL]+[panel.path(g) for g in range(4)]:
        assert sha256(path.read_bytes()).hexdigest() == hashes[str(path)]
    history = panel.sim.play.read(panel.CAL)
    clocks = {h['seed']: c['carry'] for h, c in zip(history['records'], history['predictions'], strict=True)}
    for g in range(4):
        with panel.view(g):
            for r in panel.sim.play.read(panel.path(g)):
                if r['role'] != 'carry' or r['level'] is None:
                    continue
                stop = next((t['i'] for t in r['trace'] if t['stopped']), None)
                if stop is None:
                    continue
                assert any(t['started'] for t in r['trace'])
                records.append(offer(r, stop, clocks[r['seed']]))
                print(r['seed'], process_time(), flush=True)
    assert [r['seed'] for r in records] == [84502,84507,84509,84511,84514]
    raw = json.dumps(dict(records=records, hashes=hashes), allow_nan=False, separators=(',', ':')).encode()
    (ROOT/'marks.json.gz').write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


if __name__ == '__main__':
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    generate()
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print('Python CPU', process_time()-start, 'child CPU', child.ru_utime+child.ru_stime)
