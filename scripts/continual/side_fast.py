"""CL1796. Equivalent color-mixture lookup on decoded BGR images, no simulator."""
import numpy as np

from . import side_mix, side_mass


class _Pause:
    """Accumulate an exact per-channel median of five images without retaining a stack."""
    def __init__(self):
        self.colors, self.radii = [], []

    def add(self, image, mark):
        x, y, r = mark
        x, y, k = round(x), round(y), round(.45*r)
        patch = image[y-k:y+k+1, x-k:x+k+1]
        self.colors.append(np.median(patch.reshape(-1, 3), axis=0))
        self.radii.append(r)
        n = len(self.radii)
        if n in (1, 3):
            self.first = image.copy()
        elif n in (2, 4):
            # Own both buffers: the caller may reuse the camera image.
            high = np.maximum(self.first, image)
            low = np.minimum(self.first, image, out=self.first)
            self.first = None
            if n == 2:
                self.low, self.high = low, high
            else:
                # The two middle values are max(lower pair) and min(upper pair)
                # in unspecified order. Sort only those two.
                a = np.maximum(self.low, low, out=self.low)
                b = np.minimum(self.high, high, out=self.high)
                self.low = np.minimum(a, b, out=low)
                self.high = np.maximum(a, b, out=high)
        elif n == 5:
            np.maximum(self.low, image, out=self.low)
            np.minimum(self.low, self.high, out=self.low)
            return (np.median(self.colors, axis=0).astype(np.float32),
                    float(np.median(self.radii)), self.low.astype(np.float32))


def calibration(views):
    if len(views) < 5:
        return side_mix.calibration(views)
    pause = _Pause()
    for image, mark in views[:5]:
        result = pause.add(image, mark)
    return result


def _weights(image, bg, color):
    """Contiguous channel operations. Preserve float32 arithmetic and reduction order."""
    import cv2
    backgrounds = cv2.split(bg)
    a, b, c = (v-plane for v, plane in zip(color, backgrounds, strict=True))
    i, j, k = (v-plane for v, plane in zip(cv2.split(image), backgrounds, strict=True))
    norm = a*a + b*b + c*c
    fill = (a*i + b*j + c*k) / np.maximum(norm, 1.)
    np.clip(fill, 0., 1., out=fill)
    i -= fill*a
    j -= fill*b
    k -= fill*c
    error = np.sqrt(i*i + j*j + k*k)
    mask = (norm > 3600.) & (error < 32.) & (fill > .14)
    return fill, mask


def locate(image, setup, forecast, role='learn'):
    """Same call convention and geometric tests as side_mix.locate."""
    import cv2
    color, r, base = setup
    if role == 'color':
        color = np.array([0., 165., 255.], np.float32)
    x, y = forecast
    x0, x1 = max(0, round(x-3*r)), min(image.shape[1], round(x+3*r))
    y0, y1 = max(0, round(y-5*r)), min(image.shape[0], round(y+5*r))
    if x1-x0 < r or y1-y0 < r:
        return
    bg = base[y0:y1, x0:x1]
    if role == 'flat':
        bg = np.full_like(bg, np.mean(bg))
    fill, mask = _weights(image[y0:y1, x0:x1], bg, color)
    _, label, stats, _ = cv2.connectedComponentsWithStats(mask.view(np.uint8))
    result = []
    for index in np.flatnonzero(stats[1:, 4] >= r*r)+1:
        left, top, width, height = stats[index, :4]
        ys, xs = np.where(label[top:top+height, left:left+width] == index)
        ys += top
        xs += left
        w = fill[ys, xs].astype(float)
        area = w.sum()/(np.pi*r*r)
        if not .5 < area < 1.5:
            continue
        w /= w.sum()
        u, v = w@xs, w@ys
        spread = float(np.sqrt(max(0., 12*w@((ys-v)**2-(xs-u)**2)))/r)
        center = [float(u+x0), float(v+y0)]
        delta = float(np.linalg.norm(np.subtract(forecast, center))/r)
        if spread >= 1.1 and delta <= 1.:
            result.append(dict(delta=delta, center=center, area=float(area), spread=spread))
    if len(result) == 1:
        return result[0]


class Reader(side_mass.Reader):
    """Staged calibration and accelerated lookup. Keep CL1793's learning rule."""
    def __init__(self):
        super().__init__()
        self._pause = _Pause()

    def read(self, t, im, ball):
        if self.history and self.history[-1][0] >= t:
            raise ValueError('Repeated or late observation')
        if self.setup is None:
            if ball is not None:
                self.history.append((t, ball))
                self.setup = self._pause.add(im, ball)
                if self.setup is not None:
                    self.pause = float(np.median([x[1] for _, x in self.history]))
                    self._pause = None
            return
        color, r, _ = self.setup
        f = side_mix.predict(self.history, t, r)
        mark = locate(im, self.setup, f) if f is not None else None
        area = float(np.median(self.lessons)) if self.lessons else None
        out = dict(n=len(self.lessons), area=area, mark=mark,
                   forecast=None if f is None else f.tolist(), color=color.tolist(), radius=r)
        if ball is not None:
            if mark and np.linalg.norm(np.subtract(mark['center'], ball[:2])) <= .5*r:
                if 1.8*r <= mark['center'][1]-self.pause <= 5.5*r:
                    self.lessons.append(mark['area'])
            self.history.append((t, ball))
        return out
