"""CL2050. Check every pre-activation observation and command in the acquisition bank."""
from time import process_time
import numpy as np
from . import response_smooth43_practice as earlier
from .response_expiry50_practice import optical, bank, evidence, TICKS, fast


def verify(data, body):
    world = earlier.arm(data, body)
    drops = fast.d.Drops(data.params, data.delay, data.scale, data.noise)
    a = fast.Side(drops, world.start, data.lateral)
    b = optical.Empirical(drops, world.start, data.lateral, evidence.draws(data))
    n = len(data.seed)
    # All rates are zero before activation. A shared rest projection is exact until that read.
    hold = np.zeros((n, 5))
    seen = np.zeros(n, bool)
    reads = 0
    for k in range(TICKS):
        left, right = a.read(k), b.read(k)
        left[2][:] &= a.since <= 3
        for x, y in zip(left, right, strict=True):
            np.testing.assert_array_equal(x[~seen], y[~seen])
        reads += int((~seen).sum())
        seen |= left[2]
        if seen.all():
            break
        dense = world.step(hold, dense=True)
        a.record(dense)
        b.record(dense)
    return reads, int(seen.sum())


def main():
    start = process_time()
    for name in ("practice", "screen"):
        for body in bank.BODIES:
            read, count = verify(bank.read(name, body), body)
            print(name, body, read, count)
    print("Verified CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
