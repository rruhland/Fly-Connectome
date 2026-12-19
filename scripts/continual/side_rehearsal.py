"""CL600. Disconnected file-only rehearsal for the CL598 feedback rule."""
from argparse import ArgumentParser
from pathlib import Path
import json
from unittest.mock import patch
from . import axis_rehearsal as previous, drift_echo as feedback

ROOT = Path('artifacts/cl600_side_rehearsal')
mount = previous.mount


def motor(data,angle,role):
    instance = previous.motor(data,angle,role)
    p = instance.player
    p.echo = feedback.Memory('half')
    update = p.update
    def read(packet):
        update(packet)
        v = packet[2]
        p.cue[0] += p.echo.read(p.tick,p.deadline,v-p.axis*(p.axis@v))
    p.update = read
    return instance


def check(folder,role,bus_ns,roll_deg):
    with patch.object(mount,'motor',motor):
        return previous.checked.check(folder,role,bus_ns,roll_deg)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--role',choices=('online','frozen'),required=True)
    cli.add_argument('--bus-ns',type=int,required=True)
    cli.add_argument('--roll-deg',type=float,required=True)
    result = check(**vars(cli.parse_args()))
    print(json.dumps(result,allow_nan=False))
    if result['blocked'] is not None:
        raise SystemExit(1)
