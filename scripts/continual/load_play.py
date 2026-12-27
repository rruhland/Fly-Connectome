"""CL1822. Independent camera play on paired simulated inverse and delayed responses."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import early_load as fit, repeat_land as reference
from .repeat_land import player, gap, trial, old

ROOT = Path('artifacts/cl1822_load_play')
FIRST = 182201
ROLES = ('signed','frozen','delay')
HOLD = (24,25,26,27)
INDEX = (*range(16),*HOLD)


def group(i):
    return 2*((i//2+i//4)%2)


def response(role):
    data = json.loads(fit.FIT.read_bytes())
    return data['calibration']['delay' if role=='delay' else 'signed']['normalized']


def setup(i):
    u = np.random.default_rng(1822100+i).uniform
    a = (-1)**(i//2+i//8)*u(.35,3.7)
    pos = (u(-.0085,.0085),u(-.0085,.0085),u(-2.6,2.6))
    level = (.62,.76,.79,.65)[(i%2)+2*(i//8%2)]
    return a,int(u(202,268)),pos,u(.002,.025),level if i<16 else None


def launch(seed):
    u = np.random.default_rng(1822200+seed).uniform
    return u(-.059,.059),np.r_[u(-10.,10.),u(-4.,4.,2)]


def folder(role):
    return ROOT/role


def mode(i,role):
    return 'select' if i>=24 else 'frozen' if role=='frozen' else 'active'


def path(i,role):
    return folder(role)/f'{mode(i,role)}-{i}.json.gz'


@contextmanager
def config(i,role):
    row = response(role)
    m = mode(i,role)
    with (patch.dict(gap.SIM.MISSING,one=()),
          patch.multiple(player,FIRST=FIRST,curves=lambda _:[row,row],profile=setup,launch=launch),
          patch.object(trial,'group',group),player.config(m),
          patch.object(trial,'ROOT',folder(role)),patch.object(old,'ROOT',folder(role))):
        yield m


def inputs():
    return [ROOT/'PROTOCOL.md',Path(__file__),Path(fit.__file__),fit.FIT,
            Path(reference.__file__),*reference.inputs()]


def generate(i,role,pins):
    folder(role).mkdir(exist_ok=True)
    with config(i,role) as m:
        if (folder(role)/f'cost-{m}-{i}.json').exists():
            return
        trial.generate(i,m,pins)


if __name__=='__main__':
    pins = old.src.pins(inputs())
    for j in INDEX[slice(*map(int,sys.argv[1:]))]:
        for role in ROLES if j<16 else ('signed','delay'):
            generate(j,role,pins)
