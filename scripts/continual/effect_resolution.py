"""CL576. Use the action resolution of a practiced skill as a new effort unit."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from .free_steering import base,prior,runner,source
from . import free_steering

ROOT = Path('artifacts/cl576_effect_resolution')
ROLES = ('unit','cold_unit','fixed')


def resolution(approach,departure):
    x,y = np.asarray(approach),np.asarray(departure)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<3 or not np.isfinite([x,y]).all() or x@x<=0:
        raise ValueError('Unusable contact examples')
    gain = (x@y)/(x@x)
    if gain<=-1:
        raise ValueError('Non-positive sensitivity')
    residual = y-gain*x
    spread = 1.4826*np.median(abs(residual-np.median(residual)))
    return float(spread/(1+gain))


def teach():
    with np.load(source.split.DATA) as z:
        return resolution(*source.split.relative(z))


def install(player,amount):
    # The inherited motor multiplies this coefficient by the speed projection.
    # Cancel it at each read. Leave transverse steering and survey untouched.
    update = player.update
    player.effect[0] = 0.
    def read(packet):
        update(packet)
        projection = float(player.cue[0]@player.axis)
        player.effect[0,0] = amount/projection if projection>.01 else 0.
    player.update = read
    player.unit = amount


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    step = prior.transform(survey,'cold' if role=='cold_unit' else 'online',make,*args)
    install(step.__self__.player,.1 if role=='fixed' else teach())
    return base.Mask(step).step


def run(i):
    with patch.object(runner,'condition',prior.condition):
        runner.run(i,ROOT,ROLES,transform,(Path(__file__),Path(free_steering.__file__)))


if __name__=='__main__':
    run(int(sys.argv[1]))
