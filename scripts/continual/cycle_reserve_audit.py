"""CL1818. Preserve the strict five-axis terminal check and record its failures.

CL1613 brakes pitch only. The inherited CL1721 mechanical check additionally
requires all five final increments to be at most four. Audit both on identical
commands. Neither commands nor the grade or independent stop are modified.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import cycle_reserve_govern as govern, cycle_reserve_verify as verify
from .cycle_reserve_verify import data, fit


def end_record(e, u):
    start, stop = e["r"]["start"], e["stop"]
    if start is None or stop >= len(e["tape"]):
        return None
    return np.abs(u[:, stop-1]-u[:, stop-2])


def audit(e, u, validate):
    delta = end_record(e, u)
    try:
        validate(e, u)
    except AssertionError:
        if delta is None or delta.max() <= 4 or delta[:, 1:4].max() > 4:
            raise
        start, stop = e["r"]["start"], e["stop"]
        assert abs(u).max() <= 34 and abs(u[:, :, 1:4]-e["origin"]).max() <= 34
        assert abs(np.diff(u, axis=1)).max() <= 8
        assert np.all(abs(np.diff(u[:, start-2:stop, 1:4], n=2, axis=1)) <= e["x"][:, :1])
        assert np.all(u[:, stop:] == u[:, stop-1:stop])
        return dict(seed=e["r"]["seed"], delta=delta, historical_pass=False)
    return None


def run(mode):
    original = data.common.validate
    save = fit.save
    failures = []

    def check(e, u):
        record = audit(e, u, original)
        if record is not None:
            failures.append(record)
            print("Five-axis final step exceeded four", record, flush=True)

    def report(name, files, **content):
        save(name, [*files, Path(__file__)], strict_end_failures=failures, **content)

    with patch.object(data.common, "validate", check), patch.object(fit, "save", report):
        if mode == "verify":
            verify.main(len(verify.study.INDICES), wait=True)
        elif mode == "govern":
            govern.main()
        else:
            raise ValueError("Expected verify or govern")


if __name__ == "__main__":
    run(*sys.argv[1:])
