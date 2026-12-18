"""CL448. File-only motor checks. Does not import MuJoCo or open devices."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import achieved_motion,reciprocal,mount_view,drop_bus
from .table_snapshot import ROOT
from scripts.experimental import tt1065_rotary_transfer as body


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def restore(angle=None,slow=False,frozen=False):
    path = ROOT/'table.npz'
    if digest(path)!=json.loads((ROOT/'checkpoint.json').read_text())['sha256']:
        raise ValueError('Unexpected memory file')
    with np.load(path,allow_pickle=False) as z:
        m = achieved_motion.Policy(z['stride'])
        m.gram,m.target,m.n = z['gram'],z['target'],int(z['n'])
        limits,effect = z['limits'],z['effect']
    tool = body.Arm(path)
    if angle is not None:
        tool = mount_view.Survey(tool,angle)
    p = reciprocal.Player(tool,limits,m,effect,not frozen)
    return drop_bus.Bus(p,limits,drop_bus.CADENCES[0]) if slow else p


def verify(entry,angle,slow,frozen):
    agent = restore(angle,slow,frozen)
    record = entry['record']
    count = 0
    for (x,q,*_),expected in zip(record['history'],record['tape']['actions'],strict=True):
        q = np.asarray(q,float)
        x = np.asarray(x,float) if x is not None else None
        if q.shape!=(5,) or not np.isfinite(q).all() or (
                x is not None and (x.shape!=(6,) or not np.isfinite(x).all())):
            raise ValueError('Invalid observation')
        u = agent.step(x,q)
        np.testing.assert_array_equal(np.r_[u,0.],expected)
        count += 1
    return count


def run():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',ROOT/'table.npz',ROOT/'checkpoint.json'}
    files.update(Path(m.__file__) for m in (body,achieved_motion,reciprocal,mount_view,drop_bus,
                 reciprocal.body,drop_bus.pulses,drop_bus.pulses.sensor))
    files.add(Path(__file__))
    comparison = Path('artifacts/cl445_mount_view/survey.json')
    files.add(comparison)
    calibration = json.loads(comparison.read_text())['rows']
    rows = []
    for group,size,roles in [('cl442_reciprocal',2,('online','frozen')),
                             ('cl445_mount_view',3,('survey','original')),
                             ('cl446_view_transfer',4,('survey','original'))]:
        for i in range(size):
            for role in roles:
                path = Path('artifacts')/group/f'{role}-{i}.json.gz'
                files.add(path)
                with gzip.open(path) as f:
                    d = json.load(f)
                angle = None
                if role=='survey':
                    angle = (calibration[i] if group.startswith('cl445') else d['survey'])['angle']
                n = verify(d,angle,group.startswith('cl446'),role=='frozen')
                rows.append(dict(path=str(path),matched=n))
    assert 'mujoco' not in sys.modules
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    result = dict(rows=rows,total=sum(r['matched'] for r in rows),cpu=process_time()-start,pins=pins)
    (ROOT/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(rows),result['total'],result['cpu'])


if __name__=='__main__':
    run()
