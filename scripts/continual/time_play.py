"""CL1824. New camera trajectories with and without local motor retiming."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import load_play as desk, time_sense_score as previous
from .load_play import trial,old,player,gap

ROOT = Path('artifacts/cl1824_time_play')
FIRST = 182401
ROLES = ('landing','erase','full','restricted')
INDEX = (*range(20),24,25,26,27)
JS = Path(__file__).with_suffix('.cjs')


def profile(i):
    u = np.random.default_rng(1824100+i).uniform
    pos = (u(-.008,.008),u(-.008,.008),u(-2.85,2.85))
    return ((-1)**(i//2+i)*u(.5,3.65),int(u(205,264)),pos,u(.002,.023),
            None if i>=24 else (.62,.78,.65,.80)[i%4])


def curves(i):
    if i>=12:
        w = desk.response('signed' if i%4<2 else 'delay')
        return [w,w]
    u = np.random.default_rng(1824500+i).uniform
    def wave(f,lag,z):
        t = f*np.maximum(0.,np.arange(1,10)-lag)
        v = np.sqrt(1.-z*z)
        return 1.-np.exp(-t*z)*(np.cos(t*v)+z*np.sin(t*v)/v)
    a = (3,1)
    slow = np.full(a,i%4<2)
    if i>=4:
        slow[(i+i//4)%3] ^= True
    y = wave(np.where(slow,u(.71,1.05,a),u(1.29,2.3,a)),
             np.where(slow,u(.72,1.69,a),u(.02,.56,a)),u(.43,.9,a))
    y += u(.14,.34,a)*(wave(u(.9,2.6,a),u(.15,1.62,a),u(.25,.68,a))-y)
    y[:,-1] = 1.
    return [y.tolist()]*2


def group(i):
    return 2*(i%2) if i>=12 else (i+i//4)%4


def launch(seed):
    u = np.random.default_rng(1824200+seed).uniform
    return u(-.060,.060),np.r_[u(-11.,11.),u(-4.,4.,2)]


def folder(role):
    return ROOT/role


def mode(i):
    return 'active' if i<20 else 'select'


def path(i,role):
    return folder(role)/f'{mode(i)}-{i}.json.gz'


@contextmanager
def config(i,role,weights):
    w = weights[previous.ROLES.index(role)]
    law = json.loads(player.FIT.read_bytes())['w']
    cell = np.array(dict(w=law,timing=w.tolist(),erase=False),dtype=object)
    m = mode(i)
    with (patch.dict(gap.SIM.MISSING,one=()),
          patch.multiple(player,FIRST=FIRST,curves=curves,profile=profile,launch=launch,JS=JS),
          patch.object(trial,'group',group), player.config(m),
          patch.object(trial,'ROOT',folder(role)),patch.object(old,'ROOT',folder(role)),
          patch.object(trial,'policy',lambda:cell)):
        yield m


def inputs():
    return [ROOT/'PROTOCOL.md',JS,Path(__file__),Path(previous.__file__),previous.FIT,
            Path(previous.policy.__file__),*desk.inputs()]


if __name__=='__main__':
    weights = previous.weights()
    pins = old.src.pins(inputs())
    for i in INDEX[slice(*map(int,sys.argv[1:]))]:
        for k in ROLES if i<20 else ('erase',):
            folder(k).mkdir(exist_ok=True)
            with config(i,k,weights) as m:
                if not (folder(k)/f'cost-{m}-{i}.json').exists():
                    trial.generate(i,m,pins)
