"""Score the pinned transfer file, including subsets with no first exposure."""
from pathlib import Path
from unittest.mock import patch

from . import stance_phase81_transfer as transfer

ORIGINAL=transfer.pilot.inspect
SOURCES=transfer.sources


def inspect(groups):
    # The original whole-session scorer additionally computes first-offer medians.
    # After a switch no offer is an initial exposure. Summarize just the requested window.
    if any(r["j"]==0 for r in groups["carry"]):
        return ORIGINAL(groups)
    old=transfer.pilot.earlier
    stats={key:old.stats(records) for key,records in groups.items()}
    pairs={key:old.compare(groups["carry"],records) for key,records in groups.items() if key!="carry"}
    return {"all":dict(data=stats,pairs=pairs,
                       legacy_posture_effect=old.compare(groups["earlier"],groups["earlier_frozen"]),
                       axes={k:transfer.pilot.phase_score.axes(v) for k,v in groups.items()},
                       targets={k:transfer.pilot.phase_score.targets(v) for k,v in groups.items()})}


def main():
    with (patch.object(transfer.pilot,"inspect",inspect),
          patch.object(transfer,"sources",lambda:{Path(__file__),*SOURCES()})):
        transfer.score()


if __name__=="__main__":
    main()
