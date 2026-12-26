"""Estimate how to fit paddle and hand in one saved external camera view."""
import argparse
import json
from math import atan,degrees
from pathlib import Path

import cv2
import numpy as np

from . import frame_space as angle

RADIUS_MM = 76.
FOCAL = 540.


def advice(info):
    if info['direction']=='unknown':
        return info['advice']
    lines = []
    if info['back_mm']:
        lines.append(f"The face looks large. Estimated extra viewing distance {info['back_mm']:.0f} mm "
                     "along the viewing axis. Check the full scene again after any change.")
    if info['degrees']:
        lines.append(f"Estimated side camera adjustment {abs(info['degrees']):.1f}° {info['direction']} "
                     "for the proposed distance.")
    if not lines:
        lines.append('No framing change suggested from this still.')
    lines.append('Check a fresh picture showing the full paddle and the highest held ball with space above the fingers.')
    return ' '.join(lines)


def fit(image):
    base = angle.guide(image)
    if base['direction']=='unknown':
        return dict(base,back_mm=None)
    center,shape = angle.marks.black_face(image)
    radius = float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))
    factor = min(1.,72./radius) if radius>75 else 1.
    back = RADIUS_MM*FOCAL*(1/factor-1)/radius
    y = (float(center[1])-239.5)*factor
    bottom = 239.5+y+float(np.sqrt(shape[1,1]))*factor
    delta = 420.-bottom
    deg = degrees(atan((y+delta)/FOCAL)-atan(y/FOCAL)) if bottom<410 or bottom>440 else 0.
    report = dict(direction='up' if deg>0 else ('down' if deg<0 else 'keep'),degrees=round(deg,3),
                  radius_px=round(radius,2),back_mm=round(back,1),bottom_px=base['bottom_px'],
                  estimated_bottom_before_tilt=round(bottom,2))
    return dict(report,advice=advice(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('picture',type=Path)
    p.add_argument('--json',action='store_true')
    args = p.parse_args()
    try:
        if not args.picture.is_file():
            raise ValueError('Expected a single local image file')
        result = fit(next(angle.held_view.images(args.picture)))
    except (ValueError,OSError,cv2.error) as e:
        p.error(str(e))
    data = dict(notice=angle.NOTICE,assumed_radius_mm=RADIUS_MM,assumed_focal_px=FOCAL,**result)
    if args.json:
        print(json.dumps(data,allow_nan=False))
    else:
        print(angle.NOTICE)
        print('Assumes a 152 mm paddle face and 540 px focal length. Estimates are approximate.')
        print(result['advice'])


if __name__=='__main__':
    main()
