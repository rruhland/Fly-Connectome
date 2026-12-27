"""Inspect a local side image for room above a dark 152 mm paddle with red trim."""
import argparse
from pathlib import Path

import numpy as np

from . import aim_margin, held_view

NOTICE = ("Saved image only. Assumes a 152 mm paddle, 540 px lens and a ball center up to "
          "330 mm above the paddle. No device connection or readiness decision.")


def inspect(image):
    if image.shape!=(480,640,3) or image.dtype!=np.uint8:
        raise ValueError("Expected an unscaled 640 by 480 side view")
    face,shape = held_view.marks.black_face(image)
    if face is None:
        return None
    radius = float(np.sqrt(np.linalg.eigvalsh(shape)[-1]))
    return aim_margin.estimate([*face,radius])


def explain(result):
    if result is None:
        return "No clear paddle measurement. Check the full dark face, red edge and lighting."
    if result["warning"]:
        return ("The held ball or fingers may be cropped at the top. "
                "Review a saved view of the highest hold with the full paddle in frame.")
    return ("No top margin warning from this estimate. Check the ball and both finger "
            "edges directly in a saved side view. Check the wrist view separately.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("picture",type=Path)
    p = parser.parse_args()
    try:
        if not p.picture.is_file():
            raise ValueError("Expected one saved side image")
        result = inspect(next(held_view.images(p.picture)))
    except (OSError,ValueError,held_view.cv2.error) as e:
        parser.error(str(e))
    print(NOTICE)
    if result:
        print(f'Estimated vertical span to top {result["space_mm"]:.0f} mm')
    print(explain(result))


if __name__=="__main__":
    main()
