"""CL1100. Intervene on one estimate after a shared command history."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np

from . import history_effect as branch,donor_cuts as cuts
from .donor_cuts import states,run,ROLES,ROOT
from .single_donor import ORDER,source,game,motor,PITCH


def histories(slot,files):
    data = states.load(slot,files)
    files.update(Path(m.__file__) for m in (branch,cuts,run,game,game.base,game.base.fit,
                 run.live,source.base,source.job,motor,motor.train,motor.motor))
    files.update(game.job.prior.WARM)
    bank,_,_ = motor.train.training(files)
    skill = motor.Rally('carry',game.base.fit.load(files),bank)
    # Same empty residual as the game harness. Optical revision remains active.
    skill.player.memory.read = lambda key:np.zeros((46,5))
    limits = skill.player.bank.limits[:,:5]
    donors = run.evidence(files)
    result = {}
    actual = ROLES[slot]
    for i,(g,traces) in enumerate(zip(data['games'],data['traces'],strict=True)):
        skill.begin((-1,1)[i%2])
        strength = source.strength(ORDER[i])
        models = {k:run.Response(limits,k=='locked') for k in run.ROLES}
        for k,m in models.items():
            m.begin()
            if k!='current':
                m.receive(donors[ORDER[i]][int(k=='opposite')])
        starts = {r['tick'] for r in g['requests']}
        tick = 0
        for j,(p,trace) in enumerate(zip(g['points'],traces,strict=True)):
            skill.point()
            desired = np.array(p['obs'][0][3])
            for m in models.values():
                m.start(desired)
            before,moves = {},[]
            for t,(obs,log,applied) in enumerate(zip(p['obs'],trace,p['actions'],strict=True)):
                receipt,x,q,_ = obs
                q = np.asarray(q)
                if tick in starts:
                    before[t] = deepcopy(models)
                intended = skill.step(receipt,x,q,desired)
                moves.append((desired,intended))
                sent = np.array(log[0])
                for k,m in models.items():
                    if m.frozen:
                        m.last = None
                    gain,center = branch.update(m,q,sent)
                    if k==actual:
                        assert gain.tolist()==log[1] and center.tolist()==log[2]
                        u = intended.copy()
                        u[PITCH] = np.clip(((desired[PITCH]-center)/m.stride+u[PITCH])/gain,-.8,.8)
                        assert u.tolist()==log[0]
                assert np.clip(sent*strength,-.8,.8).tolist()==applied[:5]
                desired = np.clip(desired+limits[0]*intended,limits[1],limits[2])
                tick += 1
            for t,snapshot in before.items():
                plan = moves[t:t+branch.trial.H]
                plan.extend([(desired,np.zeros(5))]*(branch.trial.H-len(plan)))
                result[i,j,t] = plan,snapshot
        assert skill.requests==g['requests'] and g['history']==skill.player.memory.memory.n
    return result


original = branch.controllers


def controllers(plan,models,strength):
    # The inherited exact-response control reads stride under its old label.
    return original(plan,dict(models,fixed=models['same']),strength)


if __name__=='__main__':
    with cuts.context(),patch.multiple(branch,ROOT=ROOT,ROLES=ROLES,histories=histories,controllers=controllers):
        branch.run(int(sys.argv[1]))
