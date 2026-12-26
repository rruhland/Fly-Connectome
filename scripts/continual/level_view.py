"""Check the effect of apparent paddle tilt on saved images without connecting to an arm."""
import argparse
from itertools import islice
import json
from pathlib import Path

import cv2

from . import blade_roll,held_view

NOTICE = ('Framing only. Apparent tilt can come from the camera, grip or arm pose. '
          'This cannot verify a safe release or authorize movement.')


def preview(frames):
    captures = list(islice(frames,11))
    if len(captures)>10:
        raise ValueError('Choose a still or up to ten consecutive held side images')
    raw = held_view.inspect(captures)
    reading = blade_roll.observe(captures[0])
    result = dict(original=raw,observed=None,applied=None,preview=None)
    if reading is None:
        result['message'] = 'No paddle reference in the first frame. Check the dark face and red rim.'
        return result
    angle = reading['angle']
    applied = blade_roll.clip(angle)
    matrix = cv2.getRotationMatrix2D((319.5,239.5),applied,1.)
    leveled = held_view.inspect(cv2.warpAffine(f,matrix,(640,480),borderMode=cv2.BORDER_REPLICATE)
                                for f in captures)
    before,after = [v['counts']['aligned'] for v in (raw,leveled)]
    if applied!=angle:
        message = 'Tilt exceeds the 15 degree test range. Check the physical camera and paddle orientation.'
    elif after>before:
        message = 'Alignment improves in the preview. Check camera level and grip before repositioning the ball.'
    elif after<before:
        message = 'Alignment worsens in the preview. The blade may be a misleading reference.'
    elif not after:
        message = 'No aligned view. Check both marks and the side viewpoint.'
    else:
        message = 'No change in the number of aligned views.'
    return dict(result,observed=angle,applied=applied,preview=leveled,message=message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side',type=Path,help='One to ten saved side images, ordered by filename')
    parser.add_argument('--wrist',type=Path,help='Optional raw wrist image or folder before left rotation')
    parser.add_argument('--json',action='store_true')
    args = parser.parse_args()
    try:
        report = preview(held_view.images(args.side))
        if args.wrist:
            report['wrist'] = held_view.inspect(held_view.images(args.wrist),True)
    except (OSError,ValueError,cv2.error) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(dict(report,notice=NOTICE),allow_nan=False))
        return
    print(NOTICE)
    if report['observed'] is not None:
        print(f"First paddle angle {report['observed']:+.1f}°, preview rotation {report['applied']:+.1f}°")
    print(report['message'])
    for key in ('original','preview','wrist'):
        if not report.get(key):
            continue
        counts = report[key]['counts']
        print(f"{key.title()} view, ball in {counts['ball']} of {counts['total']} frames")
        if key!='wrist':
            print(f"  Paddle in {counts['paddle']}, aligned in {counts['aligned']}, "
                  f"both edges in {counts['both']}, stable windows {counts['stable']}")
        for line in report[key]['hints']:
            print('  '+line)


if __name__=='__main__':
    main()
