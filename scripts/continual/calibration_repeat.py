"""CL142. Repeat calibration on another four native releases and unseen grips."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import visual_calibration as base, visual_calibration_score as score
from .visual_calibration import digest,_read,_write

ROOT = Path('artifacts/cl142_calibration_repeat')
PLAN = ROOT/'PROTOCOL.md'
PROOF = base.ROOT/'results.json'
SEED = 31643000
TOOLS = (.025,-.025,.205,-.205)
PHYSICS = [dict(zip(base.drop.FIELDS,p,strict=True)) for p in (
    (1.065,.90,1.15,.94,.92,1.11,.99,2),(.935,1.09,1.24,.91,1.13,.90,1.02,1))]
ROLES = base.ROLES+('early',)
TRAIN = base.train


def train(files):
    proof = _read(PROOF)
    assert proof['advance'] and all(digest(k)==v for k,v in proof['pins'].items())
    files.update([PROOF,PLAN,Path(__file__),Path(score.__file__)])
    models,last,samples,points = TRAIN(files)
    models['early'] = base.Memory()
    vars(models['early']).update(points[1])
    assert samples==proof['samples'] and points==proof['checkpoints']
    return models,last,samples,points


@contextmanager
def context():
    cfg = dict(ROOT=ROOT,TOOLS=TOOLS,PHYSICS=PHYSICS,ROLES=ROLES,SEED=SEED)
    with patch.multiple(base,**cfg,PLAN=PLAN,train=train),patch.multiple(score,**cfg):
        yield


def report(reissue=False):
    with context():
        out = score.report(reissue)
    early = out['stats']['early']['tens']
    out['early_passed'] = early>=3 and all(early-out['stats'][k]['tens']>=2 for k in ('zero','signed','last'))
    for row in out['rows']:
        assert row['curve']['8']==row['trials']['early']['angle']
    return out


if __name__=='__main__':
    if len(sys.argv)>1:
        with context():
            base.run(int(sys.argv[1]))
    else:
        result = report(True)
        _write(ROOT/'results.json',result)
        print({k:result[k] for k in ('advance','early_passed','both','adaptation','curve','cpu')})
        for name,item in result['stats'].items():
            print(name,item)
