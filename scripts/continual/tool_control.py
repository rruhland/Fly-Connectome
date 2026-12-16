"""CL374. Transfer one observed normal change through the acquired body map."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tool_frame_score as score,single_lesson_trials as trial
from .tool_frame_score import job,controls,skill,_read,_write,digest

ROOT = Path('artifacts/cl374_tool_control')
ROLES = ('frozen','scalar','frame','reverse','truth')


def correct(arm,q,angles,limits):
    basis,_ = skill.frame(arm,q)
    if basis is None or not np.any(angles):
        return q.copy()
    n = basis[0]
    jac = arm.tangent(q)
    J = np.vstack((jac[3:]/.025,n@jac[:3]/.003,jac[:3]/.030,np.eye(5)/.22))
    target = np.r_[(n-skill.unit(angles)@basis)/.025,np.zeros(9)]
    delta = np.linalg.lstsq(J,target,rcond=None)[0]
    lo,hi = limits[1:,:5]
    return np.clip(q+delta/max(1.,np.linalg.norm(delta)/.30),lo,hi)


def location(group):
    return (job.ROOT,group) if group<4 else (controls.ROOT,group-4)


def cases(arm,group,files):
    files.update((Path(__file__),Path(job.__file__),Path(skill.__file__),Path(score.__file__)))
    player = job.actor.Player(arm,'imitate')
    estimates = trial.load(job.ROOT/'results.json.gz',files)['groups'][group]
    folder,slot = location(group)
    rows = trial.load(folder/f'live-{slot}.json.gz',files)['rows'][:16]
    path = folder/f'cuts-{slot}.npz'
    files.add(path)
    with np.load(path) as archive:
        if 'index' in archive:
            np.testing.assert_array_equal(archive['index'][:16],np.arange(16))
        for i,row in enumerate(rows):
            s = {k:archive[k][i] for k in archive.files if k!='index'}
            ref = trial.job.initial(player,row)
            aim = player.aim.copy()
            def issue(x,angle=0.):
                with patch.object(player,'aim',x):
                    return trial.job.commands(player,ref,player.z,angle)
            base = issue(aim)
            t = row['req']['tick']
            n = min(46,row['req'].get('recovery',t+46)-t,len(row['actions'])-t)
            np.testing.assert_array_equal(np.array(row['actions'][t:t+n])[:,:5],base[:n])
            if not i:
                yield i,s,row,base[None],[]
                continue
            donor = estimates['rows'][i-1]
            assert donor['id']==rows[i-1]['id']!=row['id']
            angles = np.array(donor['reading']['angles'] if donor['reading'] else [0.,0.])
            u = dict(frozen=base,scalar=issue(aim,donor['scalar']))
            changes = {}
            for k,v in dict(frame=angles,reverse=-angles,truth=estimates['mount']).items():
                q = correct(arm,aim,v,player.bank.limits)
                u[k] = issue(q)
                changes[k] = (q-aim).tolist()
            meta = dict(id=donor['id'],hit=donor['hit'],side=donor['side'],seen=bool(donor['reading']),
                        absent=False,changes=changes,source=group)
            yield i,s,row,np.stack([u[k] for k in ROLES]),[meta]


def run(group):
    folder,slot = location(group)
    mount = job.MOUNTS[group] if group<4 else (controls.ANGLES[slot],0.)
    def load(path):
        if path!=ROOT/f'live-{slot}.json.gz':
            return _read(path)
        return _read(folder/path.name)
    def save(path,d):
        assert path==ROOT/f'trial-{slot}.json.gz'
        _write(ROOT/f'trial-{group}.json.gz',d)
    with (job.fixture(mount) if group<4 else nullcontext(),
          patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,ANGLES=[mount[0]]*4,
             cases=lambda arm,i,files:cases(arm,group,files),_read=load,_write=save)):
        trial.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
