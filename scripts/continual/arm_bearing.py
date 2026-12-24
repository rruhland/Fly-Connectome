"""CL837. Register a public, stationary side view to a single example image."""
import json
from pathlib import Path
import cv2
import numpy as np
from .desk_marks import black_face

ROOT = Path('artifacts/cl837_arm_bearing')
TEMPLATE = Path('artifacts/cl829_gripper_reference/side.png')
# Patches in that one training image, chosen before new rendering.
LOWER = ((128, 287, 181, 327), (140, 289, 175, 315), (112, 307, 146, 332),
         (55, 288, 105, 326), (40, 301, 85, 345), (95, 292, 141, 333),
         (134, 297, 180, 330))
UPPER = ((133, 245, 186, 289), (107, 249, 141, 296), (137, 257, 173, 291))


def locate(im):
    center, shape = black_face(im)
    if center is None:
        return None
    axes, vectors = np.linalg.eigh(shape)
    x, y = vectors[:, -1]
    if axes[0] <= 0 or abs(x) < 1.e-8:
        return None
    return center, np.sqrt(axes), float(np.degrees(np.arctan(y/x)))


def dark(im):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return np.clip((119.-gray.astype(np.float32))/76., 0., 1.)


def peak(scores):
    """Integer peak with an independent three-sample parabolic fit on each axis."""
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    result = np.array([x, y], dtype=float)
    for k, (line, i) in enumerate(((scores[y], x), (scores[:, x], y))):
        if 0 < i < len(line)-1:
            left, middle, right = line[i-1:i+2]
            curvature = 2.*middle-left-right
            if curvature > 1.e-6:
                result[k] += .5*(right-left)/curvature
    return result, float(score)


def register(image, reference, box, initial, margin):
    left, top, right, bottom = box
    template = reference[top:bottom, left:right]
    h, w = template.shape
    x, y = np.rint(initial).astype(int)
    a, b = max(0, left+x-margin), max(0, top+y-margin)
    area = image[b:bottom+y+margin, a:right+x+margin]
    if area.shape[0] < h or area.shape[1] < w:
        return np.asarray(initial, dtype=float), 0.
    offset, score = peak(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED))
    return offset+[a-left, b-top], score


def relative(offsets):
    p = np.asarray(offsets, dtype=float)
    return (p-p.mean(axis=0)).ravel()


class Bearing:
    """Only BGR image evidence and learned constants enter the public observer."""
    def __init__(self, reference):
        self.center, self.axes, self.angle = locate(reference)
        self.template = dark(reference)

    def align(self, image):
        observation = locate(image)
        if observation is None:
            return None
        center, axes, angle = observation
        # Remove the observed blade angle and scale before comparing arm parts.
        matrix = cv2.getRotationMatrix2D(tuple(center), angle-self.angle, self.axes[1]/axes[1])
        matrix[:, 2] += self.center-center
        arm = cv2.warpAffine(dark(image), matrix, (264, 424))
        # Perspective and size cues from the image, without camera calibration.
        geometry = np.r_[axes[0]/axes[1], axes[1], center]
        return arm, geometry

    def measure(self, aligned, camera):
        if aligned is None:
            return None, None
        arm, geometry = aligned
        box = (46, 243 if camera else 288, 184, 340)
        shift, strength = register(arm, self.template, box, (0, 0), 46)
        if strength < .52:
            return None, dict(strength=strength)
        offsets, corr = zip(*(register(arm, self.template, part, shift, 13)
                              for part in (LOWER+UPPER if camera else LOWER)))
        evidence = dict(strength=strength, local=list(corr), offsets=np.array(offsets).tolist())
        return np.r_[relative(offsets), geometry], evidence


def fit(examples):
    X, y = map(np.asarray, zip(*[(x, y) for x, y in examples if x is not None]))
    center = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0), .0001)
    X = (X-center)/scale
    beta = np.linalg.solve(X.T@X + np.eye(X.shape[1]), X.T@(y-y.mean()))/scale
    return dict(n=len(X), center=center.tolist(), intercept=float(y.mean()), coef=beta.tolist())


def predict(model, example):
    if example is None:
        return 0.
    return float(model['intercept']+(example-model['center'])@model['coef'])


def summarize(observer, frames):
    aligned = [observer.align(frame) for frame in frames]
    return {key: [observer.measure(view, camera) for view in aligned]
            for key, camera in [('bearing', True), ('lower', False)]}


def collect(observations):
    valid = [x for x, note in observations if x is not None]
    return np.median(valid, axis=0) if len(valid)*2 > len(observations) else None


def estimate(frames):
    """Return a signed angle in degrees and a flag for a usable reference."""
    model = json.loads((ROOT/'model.json').read_text())
    observer = Bearing(cv2.imread(str(TEMPLATE)))
    sample = collect([observer.measure(observer.align(frame), True) for frame in frames])
    return predict(model, sample), sample is not None
