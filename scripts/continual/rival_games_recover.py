"""CL1970. A flight projection beyond the estimator's horizon is missing evidence."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import rival_games_native as study, credit_cue, arrival_clock as cam, packet_revision


@contextmanager
def supported():
    old = credit_cue.eligible
    delta = packet_revision.change
    absent = []

    def can_arrive(role,x,paid):
        permitted = old(role,x,paid)
        if not permitted or x[1]<=cam.PLANE:
            return permitted
        try:
            cam.flight(x)
        except ValueError as exc:
            if str(exc)!="no arrival":
                raise
            absent.append(["cue",list(x)])
            return False
        return True

    def correction(a,b):
        try:
            return delta(a,b)
        except ValueError as exc:
            if str(exc)!="no arrival":
                raise
            absent.append(["revision",list(b)])
            return np.zeros(6),0.

    with patch.object(credit_cue,"eligible",can_arrive),patch.object(packet_revision,"change",correction):
        yield absent


if __name__=="__main__":
    with supported() as missing:
        try:
            study.run()
        finally:
            print("unsupported observations",missing,flush=True)
