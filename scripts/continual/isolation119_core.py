"""Two-view color consistency at the first reversal. Diagnostic only."""
import numpy as np

from . import isolation119_contrast as contrast


def features(before, after, x, y, radius):
    import cv2
    u, v = x+contrast._X*radius, y+contrast._Y*radius
    def crop(image):
        return cv2.remap(image.bgr, u, v, cv2.INTER_LINEAR).astype(np.float32)
    old, new = crop(before), crop(after)
    center = new[contrast._CORE]
    color = center-center.mean(axis=1, keepdims=True)
    border = contrast._BORDER
    gain = np.median((new[border]+8.)/(old[border]+8.), axis=0)
    diff = cv2.GaussianBlur(new-(old+8.)*gain+8., (5, 5), 1.)
    axis = np.median(diff[contrast._CORE], axis=0)
    axis /= max(1., float(np.linalg.norm(axis)))
    top = ((abs(contrast._X) < 1.1) & (contrast._Y < -1.2) & (contrast._Y > -2.625))
    high = diff[top]
    size = np.linalg.norm(high, axis=1)
    amount = np.count_nonzero((size > 20.) & (high @ axis < .60*size))
    return color, float(amount/256.)


def check(left, right):
    colors = np.concatenate((left[0], right[0]))
    direction = np.median(colors, axis=0)
    direction /= max(1., float(np.linalg.norm(direction)))
    low, high = np.percentile([left[0] @ direction, right[0] @ direction], (25, 75), axis=1)
    power = float(max(high))
    ratio = float(min(low))/max(1., power)
    area = max(left[1], right[1])
    return dict(power=power, ratio=ratio, area=area,
                color=power >= 12. and ratio >= .20, vertical=area < .05)


class Review(contrast.Observer):
    """Preserve the earlier cue for verification. Inspect only that observation."""
    def __init__(self):
        super().__init__()
        self.views = []
        self.result = None

    def test(self, *args):
        patch = contrast.measure(*args)
        if patch and patch.isolated:
            self.views.append(features(*args))
        return patch

    def observe(self, obs):
        v = super().observe(obs)
        if v.engage:
            self.result = check(*self.views)
        self.views.clear()
        return v
