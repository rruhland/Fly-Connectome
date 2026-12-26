"""Review external camera framing from a saved still of the stationary bare paddle."""
import argparse
import json
from math import atan, degrees, sqrt
from pathlib import Path

import cv2
import numpy as np
from . import desk_marks as marks,held_view

NOTICE = ('Saved image only. No motor or camera connection. This does not verify identity, '
          'clearance, stability or readiness to move.')


def guide(image):
    if image.shape!=(480,640,3) or image.dtype!=np.uint8:
        raise ValueError('Use the raw 640 by 480 external view without resizing or rotation')
    center,shape = marks.black_face(image)
    if center is None:
        return dict(direction='unknown',degrees=None,advice='Cannot locate a complete paddle. Check framing, contrast and rim visibility.')
    x,y = map(float,center)
    r = sqrt(shape[1,1])
    target = 420.-r
    delta = target-y
    angle = degrees(atan((target-239.5)/540.)-atan((y-239.5)/540.))
    direction = 'keep' if abs(delta)<=10 else ('up' if angle>0 else 'down')
    if direction=='keep':
        angle = 0.
        advice = 'Vertical framing is near the target. Check the highest held ball in both views.'
    else:
        advice = (f'The paddle would need to appear about {abs(delta):.0f} pixels '
                  f'{"lower" if delta>0 else "higher"} in the picture. '
                  f'This corresponds to aiming the side camera {direction} about {abs(angle):.1f}° '
                  'with the assumed lens. Recheck a new still.')
    return dict(direction=direction,degrees=round(angle,3),center_px=[round(x,2),round(y,2)],
                bottom_px=round(y+r,2),target_center_px=round(target,2),advice=advice)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('picture',type=Path)
    p.add_argument('--json',action='store_true')
    args = p.parse_args()
    try:
        if not args.picture.is_file():
            raise ValueError('Expected one local picture')
        result = guide(next(held_view.images(args.picture)))
    except (OSError,ValueError,cv2.error) as e:
        p.error(str(e))
    if args.json:
        print(json.dumps(dict(notice=NOTICE,**result),allow_nan=False))
    else:
        print(NOTICE)
        print(result['advice'])


if __name__=='__main__':
    main()
