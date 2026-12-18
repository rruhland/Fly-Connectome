"""CL588. Remove mean table motion, carry the response along gravity."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import fixed_retest as reference
from .fixed_retest import source, runner, base, prior

ROOT = Path('artifacts/cl588_gravity_axis')
ROLES = ('success','frozen','empty','mistakes','shuffled')


def estimate(approach,surface):
    x,y = np.asarray(approach,float),np.asarray(surface,float)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<2 or not np.isfinite([x,y]).all():
        raise ValueError('Unusable movement sample')
    x = x-x.mean()
    if x@x<=1.e-12:
        raise ValueError('No variation')
    return float(x@(y-y.mean())/(x@x))


def fit(data,role):
    if role not in ROLES:
        raise ValueError(role)
    groups = data['a']
    keep = np.isin(groups,[0,1,2]) & (data['won']==(role!='mistakes'))
    x = data['incoming'][keep,2]
    y = data['velocity'][keep,2]
    if role=='shuffled':
        rng = np.random.default_rng(588)
        for i in range(3):
            k = groups[keep]==i
            y[k] = rng.permutation(y[k])
    return estimate(x,y)


def install(player,slope):
    previous = player.update
    player.slope = slope
    player.effect[0] = 0.
    def update(packet):
        previous(packet)
        # Steering uses the transverse cue. Replace its axial component with
        # signed vertical approach so the drive is precisely the learned slope.
        player.cue[0] += (packet[2][2]-player.cue[0]@player.axis)*player.axis
    player.update = update
    player.effect[0,0] = slope


def build(survey,role,make,*args):
    mode = dict(empty='cold',frozen='frozen').get(role,'online')
    step = prior.transform(survey,mode,make,*args)
    with np.load(source.split.DATA) as z:
        install(step.__self__.player,fit(z,role))
    return step


def transform(*args):
    return base.Mask(build(*args)).step


if __name__=='__main__':
    with patch.object(runner,'condition',reference.condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(reference.__file__)))
