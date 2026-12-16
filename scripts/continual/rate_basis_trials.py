"""CL322. Fit from historical practice and run the CL310 simulator harness."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import continual_arrival_trials as runner,rate_basis as actor
from .continual_arrival_trials import base,motor,digest,_read,_write

ROOT = Path('artifacts/cl322_rate_basis')


def practice(files):
    from scripts.experimental import tt1065_rotary_transfer as kine
    arm,player = kine.Arm(),motor.Motor(False)
    pan,diff,keys = [],[],set()
    for slot in (2,3):
        src = runner.ROOT/f'case-{slot}.json.gz'
        files.add(src)
        data = _read(src)
        stream = actor.Stream('passive')
        for r in data['rows']:
            if r['panel']!=0:
                continue
            h = r['h']
            keys.add(r['launch'])
            f,d = actor.table.forecast(player,h)
            adjusted,theta = stream.read(f,d)
            rates,wins = [],[]
            for role in ('empirical','passive'):
                target = actor.prior.request(player,arm,h,f,adjusted,theta,role,data['sign'])
                cmd = actor.prior.movement(player,*target,h['ref'])
                ix = actor.prior.ROLES.index(role)
                np.testing.assert_array_equal(cmd,r['u'][r['index'][ix]])
                rates.append(target[1])
                wins.append(r['sides'][ix]!=0)
            if wins==[True,False]:
                pan.append(h['q'][0])
                diff.append(rates[0]-rates[1])
            stream.write(f,d,np.array(r['label']),wins[-1])
    assert len(keys)==15
    return actor.fit(pan,diff),keys,len(pan)


def run(slot):
    files = {Path(runner.__file__),Path(__file__),Path(actor.prior.__file__)}
    model,keys,n = practice(files)
    original = base.source.inputs

    def subset(pins):
        for r in original(pins):
            if r[0]:
                assert r[2]['launch'] not in keys
                yield r

    def save(path,data):
        data['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
        _write(path,data)

    def decisions(*args):
        return actor.commands(*args,model)

    with (patch.object(runner,'ROOT',ROOT),patch.object(runner,'actor',actor),
          patch.object(base.source,'inputs',subset),patch.object(actor,'decisions',decisions,create=True),
          patch.object(runner,'_write',save)):
        runner.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
