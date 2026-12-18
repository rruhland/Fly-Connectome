"""CL543. Matched frozen, cold and explicitly targeted motors."""
from pathlib import Path
import sys
from . import surface_loss as split
from .surface_loss import reflex, job, prior

ROOT = Path('artifacts/cl543_split_transfer')
ROLES = ('frozen', 'cold', 'assisted')


def transform(role, make, *args):
    if role != 'assisted':
        return split.transform(role, make, *args)
    step = make(role, *args)
    controller = step.__self__.player.controller
    controller.flight = prior.job.Exposure(controller.flight)
    return step


if __name__ == '__main__':
    job.run(int(sys.argv[1]), ROOT, ROLES, transform, (Path(__file__), Path(split.__file__),
            Path(reflex.__file__), split.DATA))
