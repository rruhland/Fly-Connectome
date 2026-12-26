"""CL1428. Score appearance of the originally visible support, offline only.

The inputs are decoded wrist pictures paired at a stationary lock and the
current public decision read. No commands, permission or simulator access.
"""
import numpy as np


def distances(delta):
    return np.einsum("ij,ij->i", delta, delta)


def compare(empty, held, mark, now):
    """Count votes for held appearance over the local background under translation."""
    if mark is None:
        return None
    if not (empty.shape == held.shape[-3:] == now.shape and empty.ndim == 3
            and held.ndim in (3, 4) and empty.shape[2] == 3):
        raise ValueError("Inconsistent BGR image dimensions")
    x, y, r = mark[:3]
    if not np.isfinite([x, y, r]).all() or r <= 0:
        return None
    x0, x1 = round(x-1.25*r), round(x+1.25*r)
    y0, y1 = round(y-3.5*r), round(y-1.3*r)
    h, w = empty.shape[:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        return None
    patch = held[..., y0:y1, x0:x1, :].astype(np.float32)
    if held.ndim == 4:
        patch = np.median(patch, axis=0)
    diff = patch-empty[y0:y1, x0:x1]
    yy, xx = np.nonzero(np.sum(diff*diff, axis=2) >= 20**2)
    if len(yy) < .25*r*r:
        return None
    target = patch[yy, xx]
    yy, xx = yy+y0, xx+x0
    ylo, yhi = int(yy.min()), int(yy.max())
    xlo, xhi = int(xx.min()), int(xx.max())

    def votes(dx, dy):
        if not (0 <= xlo+dx <= xhi+dx < w and 0 <= ylo+dy <= yhi+dy < h):
            return 0
        p = (yy+dy, xx+dx)
        wall = empty[p].astype(np.float32)
        seen = now[p].astype(np.float32)
        distinct = distances(wall-target) >= 20**2
        closer = distances(seen-target) < distances(seen-wall)
        return int(np.count_nonzero(distinct & closer))

    fixed = best = votes(0, 0)
    shift = (0, 0)
    for j in range(-16, 3):
        for i in range(-4, 5):
            dx, dy = round(i*r/8), round(j*r/8)
            score = votes(dx, dy)
            if score > best:
                best, shift = score, (dx, dy)
    return dict(pixels=len(yy), fixed=fixed, best=best, shift=shift, mark=list(mark[:3]))


def measure(empty, pictures, stamps, at):
    """Evaluate first and refreshed locks under the same decision picture."""
    if at is None:
        return None
    if len(stamps) != 11 or len(pictures) != len(stamps):
        raise ValueError("Expect two five-picture locks and a decision image")
    for start in (0, 5):
        times = [w["stamp"] for w in stamps[start:start+5]]
        if not all(np.isfinite(times)) or times != sorted(times) or times[-1] > stamps[-1]["stamp"]:
            raise ValueError("Noncausal lock")
    if not np.isfinite(at) or not stamps[-1]["stamp"]+.001 <= at:
        raise ValueError("Undelivered decision image")
    if any(w["ball"] is None for w in stamps):
        return None

    def witness(start, reference):
        mark = np.median([w["ball"][:3] for w in stamps[start:start+5]], axis=0)
        held = pictures[start:start+5]
        return compare(reference, held, mark, pictures[-1])

    return dict(first=witness(0, empty), refreshed=witness(5, empty),
                shifted=witness(0, np.roll(empty, 20, axis=1)))


def retained(evidence, key):
    """Optical consistency only. Missing evidence does not qualify."""
    field = "first" if key == "fixed" else key
    votes = "fixed" if key == "fixed" else "best"
    record = evidence and evidence[field]
    return bool(record and 2*record[votes] > record["pixels"])
