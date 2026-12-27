"""CL1713. Estimate vertical occupancy in a delivered crop, using a still reference."""
import numpy as np

from .chroma_speed import travel

GRID = np.linspace(-3., 3., 121)
OFFSETS = np.linspace(-1.8, 1.8, 37)


def profile(image, empty, center, radius, color):
    """Approximate the fraction of a scan line covered by orange relative to an empty frame."""
    x, y = center
    a, b = round(x - .66 * radius), round(x + .66 * radius)
    c, d = round(y - 3 * radius), round(y + 3 * radius)
    if radius < 3 or a < 0 or b > image.shape[1] or c < 0 or d >= image.shape[0]:
        return None
    bg = empty[c:d+1, a:b].astype(float)
    delta = color - bg
    obs = image[c:d+1, a:b] - bg
    dot = np.sum(delta * obs, axis=2)
    frac = np.clip(dot / np.maximum(900., np.sum(delta * delta, axis=2)), 0., 1.)
    values = np.interp(y + radius * GRID, np.arange(c, d + 1), frac.mean(axis=1))
    return np.maximum(0., values - .04)


def basis(kernel):
    if kernel is None or kernel.sum() < 1.:
        return None
    columns = np.interp(GRID[:, None] - OFFSETS, GRID, kernel, left=0., right=0.)
    return columns / np.maximum(1.e-8, columns.sum(axis=0))


def occupancy(matrix, values):
    """Richardson–Lucy iteration on a mixture of shifted copies of the held profile."""
    if matrix is None or values is None or values.sum() < 1.:
        return None
    p = values / values.sum()
    w = np.full(len(OFFSETS), 1 / len(OFFSETS))
    for _ in range(16):
        w *= matrix.T @ (p / np.maximum(matrix @ w, 1.e-8))
        if w.sum() <= 1.e-8:
            return None
        w /= w.sum()
    return w


def moments(w):
    if w is None:
        return None
    avg = w @ OFFSETS
    x = OFFSETS - avg
    std = np.sqrt(w @ (x * x))
    skew = w @ ((x / max(std, .1)) ** 3)
    upper = w @ np.clip((-x - .35) / .35, 0., 1.)
    lower = w @ np.clip((x - .35) / .35, 0., 1.)
    return list(map(float, (avg, std, skew, lower - upper, lower + upper)))


class Ready:
    """The operator supplies an empty view and a held interval, no pixel coordinates."""
    def __init__(self, background, refs):
        self.empty = background
        self.matrix = None
        self.radius = None
        marks = [(im, m) for im, m in refs if m is not None]
        if len(marks) < 2:
            return
        self.x, self.y, self.radius = np.median([m for _, m in marks], axis=0)
        x, y, r = map(round, (self.x, self.y, self.radius / 3))
        self.color = np.median([im[y-r:y+r, x-r:x+r] for im, _ in marks], axis=(0, 1, 2))
        kernels = [profile(im, background, m[:2], self.radius, self.color) for im, m in marks]
        if all(k is not None for k in kernels):
            self.matrix = basis(np.median(kernels, axis=0))

    def observe(self, image, ball):
        if self.radius is None or ball is None:
            return None
        u, v, r = ball
        value = profile(image, self.empty, (u, v), self.radius, self.color)
        return dict(x=(u-self.x) / self.radius, y=(v-self.y) / self.radius, scale=r / self.radius,
                    spread=travel(image, ball, self.radius),
                    shape=moments(occupancy(self.matrix, value)))
