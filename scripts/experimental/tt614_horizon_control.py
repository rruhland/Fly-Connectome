"""One fixed falsifier for the credit direction, sharing the TT613 historical roster."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt613_online_forecast as T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt614_horizon_control")
PLAN = ROOT/"protocol.json"
SOURCE = T.PLAN
BASE = T.Memory
ROLE = "permuted"


class Permuted(BASE):
    def update(self,eligibility,legal):
        # Give every horizon's credit to a different horizon. Preserve the
        # vector norm, joint, binary outcome, learning rate and bounding rule.
        shifted = None if eligibility is None else np.roll(eligibility,2,axis=0)
        super().update(shifted,legal)


def design():
    ROOT.mkdir(exist_ok=True)
    p = T.check()
    pins = [SOURCE,Path(__file__),Path(T.__file__)]
    q = dict(deck=p["deck"],pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
             reason="Interim observation on TT613 start 1: small updates preceded a large improvement. "
                    "Exploratory control on the same 24 old starts. Rotate the five horizon credits by two for every "
                    "joint after each shot. No tuning or repeated random permutations. Future experience diverges. "
                    "Require normal carry to beat this control in both median and total before attributing any gain "
                    "to the correspondence of feedback with forecast horizon. Even then confirm on separate releases.")
    if PLAN.exists() and q!=_read(PLAN):
        raise ValueError("Control changed")
    _write(PLAN,q)


def run():
    T.check()
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,Memory=Permuted,ROLES=(*T.ROLES,ROLE)):
        T.run(ROLE)


if __name__=="__main__":
    ap = ArgumentParser()
    ap.add_argument("stage",choices=("design","run"))
    design() if ap.parse_args().stage=="design" else run()
