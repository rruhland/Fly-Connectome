"""CL1814. Generate each distinct motor once per independent release."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import rate_message_fit as trained, repeat_land_score as base
from .rate_message_fit import FIT, ROOT, motor, player
from .repeat_land_score import trial,old,study,pair,src

ROLES = ('retrieve','recent','constant')
JS = Path(__file__).with_suffix('.cjs')


def inputs():
    return [*study.inputs(),JS,Path(__file__),Path(motor.__file__),Path(base.__file__),
            Path(trained.__file__),Path(motor.sight.__file__),ROOT/'PROTOCOL.md',FIT]


def load():
    d = json.loads(FIT.read_bytes())
    assert src.pins(list(map(Path,d['pins'])))==d['pins']
    return np.asarray(d['w']),np.asarray(d['mean'])


def prepared(row):
    return row['local_body'],np.array(row['prefix']['origin'][1:4])/motor.STEP


def folder(i,name):
    return ROOT/f'{i//24}-{name}'


@contextmanager
def config(i,name,delta):
    mode = 'active' if i<48 else 'select'
    law = json.loads(player.FIT.read_bytes())['w']
    cell = np.array(dict(w=law,erase=False,shift=delta.tolist()),dtype=object)
    with (patch.object(player,'JS',JS),base.config(i,mode,folder(i,name)),
          patch.object(trial,'policy',lambda:cell)):
        yield mode


def design(i,banks,original,weights,mean):
    body,origin = prepared(original)
    rates = {}
    out = {}
    for name in ROLES:
        m = banks[name].message(name,body,origin,mean) if i<48 else mean
        delta = weights@m
        use = rates.setdefault(tuple(delta),name if np.any(delta) else 'base')
        out[name] = dict(use=use,message=m.tolist(),shift=delta.tolist(),n=len(banks[name].trials))
    return out


def teach(banks,record,records):
    for name,h in banks.items():
        r = records[record[name]['use']]
        h.observe(*prepared(r),r['trace'],r['detections'])


def path(i,use):
    if use=='base':
        return base.source(i,'active')
    mode = 'active' if i<48 else 'select'
    return folder(i,use)/f'{mode}-{study.slot(i)}.json.gz'


def generate(g):
    weights,mean = load()
    h = {k:motor.History() for k in ROLES}
    paths = inputs()
    pins = src.pins(paths)
    logs = []
    for i in range(6*g,min(6*g+6,52)):
        p = path(i,'base')
        paths.append(p)
        r, = pair.read(p)
        assert r['seed']==study.FIRST+i
        records = dict(base=r)
        # Only the Ready prefix and response are passed to the common decision.
        row = design(i,h,dict(prefix=r['prefix'],local_body=r['local_body']),weights,mean)
        for name,x in row.items():
            if x['use']!=name:
                continue
            file = path(i,name)
            file.parent.mkdir(exist_ok=True)
            with config(i,name,np.array(x['shift'])) as mode:
                receipt = file.parent/f'cost-{mode}-{study.slot(i)}.json'
                if not receipt.exists():
                    trial.generate(study.slot(i),mode,pins)
                paths.extend([file,receipt])
            current, = pair.read(file)
            assert all(current[k]==r[k] for k in ('seed','warm','idle','prefix','local_body'))
            records[name] = current
        teach(h,row,records)
        logs.append(dict(i=i,rows=row))
    with (ROOT/f'decisions-{g}.json').open('x') as f:
        json.dump(dict(logs=logs,pins=src.pins(paths),cpu=pair.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    for trace in range(*map(int,sys.argv[1:])):
        if not (ROOT/f'decisions-{trace}.json').exists():
            generate(trace)
