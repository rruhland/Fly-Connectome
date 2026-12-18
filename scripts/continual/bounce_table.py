"""CL457. Carry one tool observation to a different game and motor."""
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import amount,contact_transfer as transfer,single_lesson_trials as table
from .amount import infer

ROOT = Path('artifacts/cl457_bounce_table')
ROLES = ('frozen','carry','sign','reverse','oracle')


def estimate(path,files):
    files.add(path)
    with gzip.open(path) as f:
        d = json.load(f)
    assert all(table.digest(k)==v for k,v in d['pins'].items())
    actor,player = infer.attach(False)
    r = d['record']
    for row,u in zip(r['history'],r['tape']['actions'],strict=True):
        x,q = row[:2]
        cmd = actor.step(None if x is None else np.array(x),np.array(q))
        np.testing.assert_array_equal(np.r_[cmd,0.],u)
        if player.signal:
            break
    assert player.signal==d['signal']
    return (player.signal or {}).get('degrees') or 0.


def angles(measured,truth):
    offset = float(np.deg2rad(measured))
    return [0.,offset,np.deg2rad(3.)*np.sign(offset),-offset,truth]


def cases(arm,target,files):
    files.update((ROOT/'PROTOCOL.md',infer.snapshot.ROOT/'checkpoint.json',infer.snapshot.ROOT/'table.npz'))
    files.update(Path(m.__file__) for m in (sys.modules[__name__],amount,transfer,infer,infer.snapshot,
                                           transfer.action,infer.reciprocal))
    measured = (estimate(amount.ROOT/f'donor-{target+1}.json.gz',files)
                if target else transfer.donor(0,files))
    offsets = angles(measured,table.ANGLES[target])
    player = table.actor.Player(arm,'imitate')
    rows = table.load(table.ROOT/f'live-{target}.json.gz',files)['rows']
    path = table.ROOT/f'cuts-{target}.npz'
    files.add(path)
    with np.load(path) as archive:
        assert len(rows)==24
        for i,row in enumerate(rows):
            s = {k:archive[k][i] for k in archive.files}
            ref = table.job.initial(player,row)
            commands = np.stack([table.job.commands(player,ref.copy(),player.z,v) for v in offsets])
            t = row['req']['tick']
            n = min(46,row['req'].get('recovery',t+46)-t,len(row['actions'])-t)
            np.testing.assert_array_equal(np.array(row['actions'][t:t+n])[:,:5],commands[0,:n])
            yield i,s,row,commands,[dict(measured=measured)]


def run(slot):
    write = table._write
    with patch.multiple(table,ROLES=ROLES,cases=cases,_write=lambda p,d:write(ROOT/p.name,d)):
        table.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
