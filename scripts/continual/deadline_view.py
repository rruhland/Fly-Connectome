"""CL493. Causal choice between staggered pair and apparent size by delivery time."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import six_seconds as study

ROOT = Path('artifacts/cl493_deadline_view')
ROLES = ('online','frozen','cold')


def schedule(n=180):
    jitter = np.random.default_rng(493).integers(0,10_000_001,size=n)
    ready = 25_000_000+jitter
    left = ready+2_250_000
    wrist = ready+16_666_667+2_250_000
    pose = 33_333_333+jitter
    assert (left+500_000<=50_000_000).all()
    return np.maximum(wrist,pose)+500_000<=50_000_000


def run(slot):
    from . import achieved_drop as base
    optics = study.vision.vision
    old,write = optics.estimate,base._write
    both = schedule()
    def estimate(lens,outer,wrist,k,role):
        assert role=='aligned' and k%2==0
        return old(lens,outer,wrist,k,role if both[k//2] else 'outside')
    def save(path,data):
        for f in (Path(__file__),Path(study.__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(study,ROOT=ROOT,ROLES=ROLES),patch.object(
            base,'_write',save),patch.object(optics,'estimate',estimate):
        study.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
