"""CL1490. Match normal projection along the original handle across simulators."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import pitch_bridge as transfer
from .pitch_bridge import table,base,wrist,cpu,SOURCE

ROOT = Path('artifacts/cl1490_same_handle')
MODES = (*transfer.MODES,'reverse')


def desk_angle(x):
    return -x


def geometry(table_degrees):
    from . import tool_frame_capture as fixture, unseen_mount as desk
    normal = fixture.rotation(0.,np.deg2rad(table_degrees)).apply([0.,0.,1.])
    a = normal@[0.,0.,1.]
    b = desk.rotation(desk_angle(table_degrees))[:,2]@[0.,-1.,0.]
    assert abs(a-b)<1.e-12
    return [float(a),float(b)]


def estimates(group):
    return dict(**{k:desk_angle(v) for k,v in transfer.estimates(group).items()},reverse=group['final'])


def path(g,mode):
    return ROOT/f'{mode}-{g}.json.gz'


def run(g):
    src = json.loads(SOURCE.read_text())
    assert src['passed']
    values = estimates(src['groups'][g])
    agreement = geometry(table.ANGLES[g])
    angles = tuple(map(desk_angle,table.ANGLES))
    raw = {}
    with (patch.object(transfer,'ROOT',ROOT),patch.object(table,'ANGLES',angles)):
        for mode in MODES:
            raw[mode] = transfer.drop(g,mode,values.get(mode))
            print(g,mode,raw[mode],cpu(),flush=True)
    assert len(set(raw.values()))==1
    with (ROOT/f'cost-{g}.json').open('x') as f:
        pins = {str(p):table.frame.digest(p) for p in
                (Path(__file__),Path(transfer.__file__),ROOT/'PROTOCOL.md',SOURCE,*[path(g,m) for m in MODES])}
        json.dump(dict(cpu=cpu(),raw=raw,pins=pins,handle=agreement),f)
        f.write('\n')


if __name__=='__main__':
    run(int(sys.argv[1]))
