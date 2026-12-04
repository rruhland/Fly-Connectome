"""Preserve the sealed acquisition and normalize its count when writing a model."""
from unittest.mock import patch

from . import tt473_induced_receives as e
from .tt4_transfer_trial import _write


def write(path, payload):
    # NumPy's bool reduction yields an int64 under sum. Convert only this
    # bookkeeping scalar; no trial, sensor input, or learned coefficient moves.
    if path==e.MODEL:
        payload=dict(payload,learned=int(payload["learned"]))
    return _write(path,payload)


if __name__=="__main__":
    with patch.object(e,"_write",write):
        e.main()
