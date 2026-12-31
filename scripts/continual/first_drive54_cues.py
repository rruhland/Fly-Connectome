"""CL2054. Common fresh projected observations up to the first action opportunity."""
import argparse
from dataclasses import replace
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import edge_return_session as active, response_expiry50_practice as earlier
from .response_rate39_live import live, dev

ROOT = Path("artifacts/cl2054_first_drive")
GATES = ("paired", "earlier")
CHOICE = (0, 1, 4, 6)
CLOCK = live.s.stream
COLUMNS = ("when", "height", "speed", "lateral", "side_speed", "right", "age", "dt", "fresh")
SEEDS = {"pilot": 540100, "practice": 540300, "screen": 540800}


class Observer(live.replay.Optics):
    def __init__(self, cue):
        if cue not in GATES:
            raise ValueError("Unknown gate")
        super().__init__("paired")
        self.early = cue == "earlier"

    def observe(self, obs):
        out = super().observe(obs)
        return replace(out, engage=bool(out.engage or self.early and out.candidate))


def capture(when, now, cue, screen):
    return [when, cue.height, cue.speed, cue.lateral, screen.speed, screen.previous[1],
            now-cue.stamp, cue.dt, float(screen.fresh)]


def stationary(samples, p, i, j):
    lens = dev.lenses(i, j)
    observer = live.replay.Optics("paired")
    screen = active.Screen()
    q = tuple(p[:5])
    x = np.zeros((2, len(COLUMNS)))
    x[:, 0] = earlier.TICKS
    for k, sample in enumerate(samples):
        frames = lens.step(sample)
        t = float(sample[-1, 0])
        obs = CLOCK.Observation(t, None, q, q, q, None, lens.blade, frames, False, False, True)
        vision = observer.observe(obs)
        cue, fresh = screen.read(obs.frames, obs.blade, vision.stamp, obs.time)
        if fresh:
            if (vision.engage or vision.candidate) and x[1, 0] == earlier.TICKS:
                x[1] = capture(k, t, cue, screen)
            if vision.engage:
                x[0] = capture(k, t, cue, screen)
                break
    return x


def indices(n):
    return np.arange(n).reshape(-1, 8)[:, CHOICE].ravel()


def offers(name, body):
    data = earlier.bank.read(name, body)
    return data.take(indices(len(data.seed)))


def build(name):
    data = offers(name, "train")
    second = offers(name, "desk")
    output = []
    with patch.object(dev, "STUDY", SEEDS[name]):
        for ix in np.arange(len(data.seed)).reshape(-1, 32):
            arms = [earlier.arm(x.take(ix), k) for x, k in ((data, "train"), (second, "desk"))]
            start = arms[0].start
            u = np.zeros((len(ix), earlier.TICKS-1, 5))
            rest = arms[0].advance(u, dense=True)
            # A stationary start and zero issues leave both arm families at rest.
            np.testing.assert_array_equal(arms[1].start, start)
            np.testing.assert_array_equal(arms[1].advance(u, dense=True), rest)
            for at, j in enumerate(ix):
                sequence = [start[at:at+1], *rest[at]]
                output.append(stationary(sequence, data.params[j], j//4, CHOICE[j % 4]))
    return np.stack(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SEEDS)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    dev.locked()
    start = process_time()
    data = build(args.name)
    path = ROOT/f"{args.name}.npy"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            np.save(stream, data)
    np.testing.assert_array_equal(data, np.load(path, allow_pickle=False))
    print(args.name, data.shape, (data[:, :, 0] < earlier.TICKS).sum(0),
          (data[:, 1, 0] < data[:, 0, 0]).sum(), "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
