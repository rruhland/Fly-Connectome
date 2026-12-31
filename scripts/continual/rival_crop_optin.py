"""Opt in to CL1996 for one serial court process with the usual CL1962 interface."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import rival_crop as camera, rival_rgb_capture as full


def sources():
    """Include these in the trial's source manifest alongside the original pins."""
    return {Path(__file__), Path(camera.__file__)}


@contextmanager
def enabled():
    """Wrap court construction and all captures. Changes modules until exit."""
    if full.lens is camera.lens or full.rival_rgb.inclination is camera.inclination:
        raise RuntimeError("Overlapping camera contexts")
    with (patch.object(full, "lens", camera.lens),
          patch.object(full.rival_rgb, "inclination", camera.inclination)):
        yield
