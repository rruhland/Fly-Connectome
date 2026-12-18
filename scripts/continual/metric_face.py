"""CL484. Check a stationary 100 mm pattern in two calibrated local views."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from . import face_check as plain

SIGMA = .5
LIMIT = float(chi2.ppf(.999, 26))
A = np.arange(8)*np.pi/4
POINTS = .05*np.column_stack([np.cos(A), np.sin(A), np.zeros(8)])


def fit(outside, wrist, pixels):
    pixels = np.asarray(pixels, dtype=float)
    if pixels.shape != (8,4):
        raise ValueError('Expected the eight numbered mark pairs')
    quick = plain.check(outside, wrist, pixels)
    if quick['issue'] is not None:
        return quick
    eyes = outside, wrist
    # Initialize with rigid alignment of the measured locations, allowing
    # either face of the pattern to point upwards.
    points = []
    for row in pixels:
        a, b = outside.ray(row[:2]), wrist.ray(row[2:])
        u, v = np.linalg.lstsq(np.column_stack((a, -b)), wrist.eye-outside.eye, rcond=None)[0]
        points.append(.5*(outside.eye+u*a+wrist.eye+v*b))
    center = np.mean(points, axis=0)
    u, s, vh = np.linalg.svd((np.stack(points)-center).T@POINTS)
    u[:, 2] *= np.linalg.det(u@vh)
    initial = np.r_[center, Rotation.from_matrix(u@vh).as_rotvec()]

    def project(x):
        points = Rotation.from_rotvec(x[3:]).apply(POINTS)+x[:3]
        return [camera.project(points) for camera in eyes]

    def residual(x):
        return (np.column_stack([uvz[:, :2] for uvz in project(x)])-pixels).ravel()

    result = least_squares(residual, initial, max_nfev=30)
    if not result.success or not np.isfinite(result.fun).all():
        return dict(issue='fit')
    if any((v[:, 2]<=0).any() for v in project(result.x)):
        return dict(issue='depth')
    score = float(result.fun@result.fun/SIGMA**2)
    metrics = dict(rms_px=float(np.sqrt(np.mean(result.fun**2))), chi2=score, limit=LIMIT)
    if score>LIMIT:
        return dict(issue='metric', **metrics)
    normal = Rotation.from_rotvec(result.x[3:]).as_matrix()[:,2]
    if normal[2]<0:
        normal *= -1
    return dict(issue=None, normal=normal.tolist(), from_up_deg=plain.angle(normal, np.array([0.,0.,1.])),
                **metrics)


def measure(data):
    return fit(plain.lens(data['outside']), plain.lens(data['wrist']), data['pixels'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file', type=Path)
    args = cli.parse_args()
    print(json.dumps(measure(json.loads(args.file.read_text())), allow_nan=False, indent=2))
