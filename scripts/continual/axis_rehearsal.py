"""CL592. Offline aggregate timing only. Use an isolated process on immutable files."""
from argparse import ArgumentParser
from pathlib import Path
import json
from unittest.mock import patch
import numpy as np
from . import checked_rehearsal as checked, gravity_axis as learned

ROOT = Path('artifacts/cl592_axis_rehearsal')
mount = checked.rehearsal
original = mount.motor


def motor(data,angle,role):
    instance = original(data,angle,role)
    with np.load(learned.source.split.DATA) as z:
        learned.install(instance.player,learned.fit(z,'success'))
    return instance


def check(folder,role,bus_ns,roll_deg):
    with patch.object(mount,'motor',motor):
        return checked.check(folder,role,bus_ns,roll_deg)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--role',choices=('online','frozen'),required=True)
    cli.add_argument('--bus-ns',type=int,required=True)
    cli.add_argument('--roll-deg',type=float,required=True)
    args = cli.parse_args()
    result = check(**vars(args))
    print(json.dumps(result,allow_nan=False))
    if result['blocked'] is not None:
        raise SystemExit(1)
