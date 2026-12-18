"""CL491. Read local tick-aligned recordings using only encoder precision."""
import argparse
import json
import numpy as np
from pathlib import Path
from . import rehearsal_stop as guard
from .rehearsal_stop import shadow


def quantized(data):
    _,_,readings = shadow.validate(data)
    return dict(data,encoders=[dict(r,q=shadow.bus.pulses.sensor.encoder(
        np.array(r['q'],float)).tolist()) for r in readings])


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    root = cli.parse_args().folder
    rows,data = [json.loads((root/f'{name}.json').read_text()) for name in ('frames','control')]
    print(json.dumps(guard.replay(root,rows,quantized(data)),allow_nan=False,indent=2))
