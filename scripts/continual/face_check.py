"""CL483. File-only diagnostic of a stationary face using corresponding pixels."""
import argparse
import json
from pathlib import Path
import numpy as np
from .camera_replay import lens


def angle(a, b):
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b)), a@b)))


def plane(points):
    center = np.mean(points, axis=0)
    _, s, axes = np.linalg.svd(points-center, full_matrices=False)
    n = axes[-1]
    if n[2]<0:
        n = -n
    return n, float(np.max(np.abs((points-center)@n))), float(s[1]/np.sqrt(len(points)))


def check(outside, wrist, pixels):
    """Each row gives the same physical point in two registered, rectified views."""
    uv = np.asarray(pixels, dtype=float)
    if uv.ndim!=2 or uv.shape[1]!=4 or len(uv)<5 or not np.isfinite(uv).all():
        raise ValueError('Expected at least five finite [outside u,v, wrist u,v] rows')
    if np.any(uv<0) or np.any(uv>=[640,480,640,480]):
        return dict(issue='bounds')
    if any(len(np.unique(x, axis=0))!=len(uv) for x in (uv[:, :2],uv[:, 2:])):
        return dict(issue='duplicate')
    points = []
    gaps = []
    for row in uv:
        a, b = outside.ray(row[:2]), wrist.ray(row[2:])
        a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
        if np.linalg.norm(np.cross(a, b)) < .052:
            return dict(issue='parallel')
        u,v = np.linalg.lstsq(np.column_stack((a,-b)), wrist.eye-outside.eye, rcond=None)[0]
        if min(u,v)<=0:
            return dict(issue='depth')
        x,y = outside.eye+u*a, wrist.eye+v*b
        gaps.append(np.linalg.norm(x-y))
        points.append(.5*(x+y))
    gap = float(max(gaps))
    if gap>.008:
        return dict(issue='ray_gap', max_ray_mm=gap*1000)
    points = np.stack(points)
    n, residual, spread = plane(points)
    if spread<.020:
        return dict(issue='narrow', minor_rms_mm=spread*1000)
    if residual>.004:
        return dict(issue='nonplanar', max_plane_mm=residual*1000)
    fits = [plane(np.delete(points, i, axis=0)) for i in range(len(points))]
    if any(s<1.e-6 for _,_,s in fits):
        return dict(issue='degenerate')
    sensitivity = max(angle(n,m) for m,_,_ in fits)
    if sensitivity>2.:
        return dict(issue='sensitive', leave_one_out_deg=sensitivity)
    return dict(issue=None, n=len(points), normal=n.tolist(), from_up_deg=angle(n, np.array([0.,0.,1.])),
                max_ray_mm=gap*1000, max_plane_mm=residual*1000, minor_rms_mm=spread*1000,
                leave_one_out_deg=sensitivity)


def measure(data):
    return check(lens(data['outside']), lens(data['wrist']), data['pixels'])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file', type=Path)
    args = cli.parse_args()
    print(json.dumps(measure(json.loads(args.file.read_text())), allow_nan=False, indent=2))
