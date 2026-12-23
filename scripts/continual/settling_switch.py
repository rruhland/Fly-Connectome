"""CL716. Reconstruct measured movements, then impose hidden motion and camera changes."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import desk_camera_score as tape, desk_cameras as optics
from .visible_settling import Observer, aligned, shake

ROOT = Path('artifacts/cl716_settling_switch')
CASES = ('both', 'rigid', 'flex')


def generate(ident, frames, readings):
    changed = 53 <= ident <= 56
    rig, sensor = tape.fixture('moved' if changed else 'fast')
    world = tape.Reconstructed(frames, readings)
    if changed:
        mode = optics.Flex(*optics.oscillator())
        mode.omega *= 1.27
        world.bend = [0.]
        for dt, dz in zip(np.diff(world.reads), np.diff(world.heights), strict=True):
            world.bend.append(mode.advance(dt, dz/dt))
    camera = rig.table()
    streams = [optics.Stream(rig, sensor, False, 71600+ident) for _ in range(2)]
    observers = {k: Observer() for k in CASES}
    views, reads = [], []
    events = sorted([(float(r['read_ms'])/1000, 0, r) for r in readings]+
                    [(float(f['read_ms'])/1000, 1, f) for f in frames]+
                    [(-.180, 1, {'frame_ms': -200.})], key=lambda x: x[:2])
    for now, is_image, data in events:
        if not is_image:
            reads.append((now, float(data['lift_mm'])))
            continue
        stamp = float(data['frame_ms'])/1000
        assert stamp <= now
        # Use only public readings already obtained. All waiting heights start at zero.
        height = aligned(reads, stamp) if reads else 0.
        scenes = [world(t) for t in sensor.exposure(stamp)]
        dv = float(np.mean([camera.project(rig.face(f))[1]-camera.project(f.base)[1] for f in scenes]))
        stream, rigid = streams
        image = stream.image(stamp, world)
        other = rigid.image(stamp, lambda t: replace(world(t), flex=0.))
        stream.index += 1
        rigid.index += 1
        samples = dict(flex=image, rigid=shake(other, dv), both=shake(image, dv))
        views.append(dict(available=now, exposure=stamp-sensor.age,
                          seen={k: observers[k].measure(img, height) for k, img in samples.items()}))

    def displacement(t):
        f = world(t)
        return float(1000*(rig.face(f)-f.base)[2])
    truth, public = [], []
    previous = 0.
    for r in readings:
        t = float(r['read_ms'])/1000
        sign = None
        if t+.100 <= world.reads[-1]+1.e-10:
            sign = 30*(displacement(t+.100)-displacement(t+2/30))
        truth.append(sign)
        public.append(dict(t=t, h=float(r['lift_mm']), target=previous))
        previous = float(r['cmd_lift_mm'])
    return dict(views=views, reads=public, truth=truth)


def main(ident):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    frames, readings = [[r for r in tape.rows(name) if int(r['id']) == ident]
                        for name in ('optical', 'readings')]
    result = generate(ident, frames, readings)
    (ROOT/f'case-{ident}.json').write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n')
    print(ident, 'Python CPU', process_time()-start)


if __name__ == '__main__':
    main(int(sys.argv[1]))
