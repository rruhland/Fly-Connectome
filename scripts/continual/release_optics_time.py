"""CL1965 observer CPU only, with images decoded before the measured interval."""
from time import process_time_ns

import numpy as np

from . import release_optics as optics, release_optics_score as suite


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time_ns()
    params = suite.sim.d.draw(np.random.default_rng(196500), 8, 60, "quick").params
    cpu = {}
    for i, p in enumerate(params):
        seed = 19650000+i
        lens = suite.render.Render(suite.sim.view(seed, bool(i % 2), "mjpg"), seed, "drop")
        world = suite.sim.c.Court(p)
        block = world.start
        stream = []
        for k in range(9):
            frames = lens.step(block)
            stream.append((float(block[-1, 0]), lens.blade, frames, lens.images))
            block = world.step(np.zeros((1, 5)), dense=True)[0]
        for _ in range(12):
            strict, marks, photos = optics.fv.Observer(), optics.Observer(), optics.Observer()
            for k, row in enumerate(stream):
                a = process_time_ns()
                reference = strict.observe_frames(*row[:3])
                b = process_time_ns()
                paired = marks.read(*row[:3])
                c = process_time_ns()
                cross = photos.read(*row)
                d = process_time_ns()
                assert reference == paired.strict == cross.strict and paired.paired == cross.paired
                kind = "warmup" if not k else "paired" if cross.paired else "other"
                cpu.setdefault(kind, []).append((b-a, c-b, d-c))
    print("CPU milliseconds, strict/paired/all image observations")
    for key, values in cpu.items():
        stats = np.quantile(np.asarray(values)*1.e-6, [.5, .95], axis=0)
        print(key, len(values), "median", stats[0].round(3), "p95", stats[1].round(3))
    print("Including rendering CPU seconds", (process_time_ns()-start)/1e9)


if __name__ == "__main__":
    run()
