"""Separate thread CPU from scheduling on six archived synthetic scenes.

The renderer is outside the repeated timing. Include the complete public
observer but no motor computation. This cannot certify a real deadline.
"""
from time import perf_counter_ns, process_time, thread_time_ns
import json

import numpy as np

from . import isolation119_examples as examples
from .isolation119_trials import ROOT, source, app, delivery, wait


class Record(examples.contrast.Observer):
    def __init__(self):
        super().__init__()
        self.log = []

    def observe(self, obs):
        self.log.append((obs, self.images))
        return super().observe(obs)


def sample(observer, log):
    for obs, images in log[:-1]:
        observer.images = images
        observer.observe(obs)
    obs, observer.images = log[-1]
    start = perf_counter_ns()
    before = thread_time_ns()
    fired = observer.observe(obs).engage
    cpu, elapsed = thread_time_ns()-before, perf_counter_ns()-start
    return [cpu, elapsed, fired]


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    p, k, _, cfg = source.source(0, 0)
    rows = []
    catalog = json.loads((ROOT/"examples.json").read_text())["samples"]
    for entry in catalog:
        j, scene = entry["j"], entry["scene"]
        camera = examples.scenes.Offer(j, 0, scene)
        record = Record()
        row = wait(p[j], k, camera, cfg, scene in examples.scenes.FREE, lambda: record)
        assert json.loads(json.dumps(row["evidence"])) == entry["evidence"]
        baseline = [(o, None) for o, _ in record.log]
        for turn in range(32):
            pair = [(app.Vision(True), baseline), (examples.contrast.Observer(), record.log)]
            if turn % 2:
                pair.reverse()
            timing = [sample(a, history) for a, history in pair]
            if turn % 2:
                timing.reverse()
            assert timing[0][2] and timing[1][2] == bool(row["cue"])
            rows.append(timing)
    timing = np.array(rows, dtype=float)[:, :, :2]*1.e-6
    report = dict(ms=np.percentile(timing, [50, 95, 99, 100], axis=0).tolist(),
                  surcharge_cpu_ms=np.percentile(timing[:, 1, 0]-timing[:, 0, 0], [50, 95, 99, 100]).tolist(),
                  over_two_ms=int((timing[:, 1, 0]-timing[:, 0, 0] > 2.).sum()),
                  n=len(rows), cpu=process_time()-start)
    print(report, flush=True)
    delivery.store(ROOT/"clock.json.gz", dict(report, rows_ns=rows))


if __name__ == "__main__":
    run()
