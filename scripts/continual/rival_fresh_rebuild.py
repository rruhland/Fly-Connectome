"""CL2028. Reproduce the pre-play enrollment in a clean, point-in-time checkout."""
import sys

from . import rival_fresh as experiment, rival_fresh_expand as wider


def rebuild():
    if any(path.exists() for path in (experiment.LOCK, experiment.DECK, wider.PREPARE,
                                      wider.RANGES, experiment.ROOT / "sources.json.gz")):
        raise FileExistsError("Use an empty CL2028 output area. Never replace an allocation.")
    with experiment.protocol():
        try:
            experiment.job.allocate()
        except ValueError as error:
            if str(error) != "Need 40 unused measured releases; found 19":
                raise
        else:
            raise RuntimeError("Historical source set differs")
    wider.generate()


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    rebuild()
