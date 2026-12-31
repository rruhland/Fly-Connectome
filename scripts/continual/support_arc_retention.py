"""CL1982. Matched synthetic delivery with simulated dropouts removed."""
from dataclasses import replace
from time import process_time
from unittest.mock import patch

from . import support_arc_entry as entry, support_arc_challenge as trial
from .support_arc_pilot import store


class Complete(trial.HeldView):
    """Preserve independent jitter and delivery times, include extra exposures."""
    def __init__(self, index, case, flags):
        super().__init__(index, case, flags)
        assert flags["loss"]
        for stream in self.pair._streams:
            assert stream.cfg.drop_probability > 0.
            stream.cfg = replace(stream.cfg, drop_probability=0.)


def run():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    lossy = [i for i in range(trial.N) if trial.profile(i, 0.)[1]["loss"]]
    rows = []
    with patch.object(trial, "HeldView", Complete):
        for i in lossy:
            for hold in (.13, .30):
                rows.append(entry.sample(i,hold))
            print(i, entry.summary(rows)["arc"], round(process_time()-t0,2), flush=True)
    store("retention", dict(rows=rows, all=entry.summary(rows), cpu=process_time()-t0))


if __name__ == "__main__":
    run()
