"""CL387. Intervene on memory before a later cue in a fixed-history rally."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import earned_cuts as cuts, fast_consensus as fast,consensus_carry as carry
from .earned_cuts import live, ROOT,digest,_read,_write

job = live.ensemble.job
ROLES = ('carry','zero','omit','first','reset')


def snapshots(panel,files):
    bank = job.motor.Motor(False)
    history = live.robust.Robust()
    omit = first = np.zeros(2)
    stream = sorted(item for s in (0,1) for item in cuts.points(2*panel+s,files))
    assert [v[0] for v in stream]==list(range(24))
    out = {}
    for i,p,save in stream:
        local = live.robust.Robust()
        for t,(leg,req) in save.items():
            key = (p['card']['id'],leg)
            assert key not in out
            prior = carry.state(history)
            memory = dict(carry=prior,zero=np.zeros(2),omit=omit,first=first,reset=carry.state(local))
            np.testing.assert_array_equal(memory['zero' if panel else 'carry'],req['estimate'])
            assert req['history']==(0 if panel else history.memory.n)
            out[key] = {k:v.tolist() for k,v in memory.items()}
            _,x,q,ref = p['obs'][t]
            f,d = live.policy.table.forecast(bank,dict(x=x,q=q,ref=ref))
            sample = live.game.game.motor.cam.measurement([u[1] for u in p['obs'][t:t+46]])
            if sample is not None:
                tick,label = sample
                assert t+tick<next((v for v in save if v>t),len(p['obs']))
                omit = prior
                history.write(f,d,label,None)
                local.write(f,d,label,None)
                if history.memory.n==1:
                    first = carry.state(history)
    return out,history.memory.n


def commands(player,arm,shift,h,r,memory):
    f,d = live.policy.table.forecast(player,h)
    rows = []
    for name in ROLES:
        theta = np.array(memory[name])
        goals = fast.recall(player.params,player.limits,arm,shift,f+d@theta,theta,h['q'],r['sign'])
        rows.append(live.ensemble.commands(player,h,goals)[5])
    return np.stack(rows)


def run(slot):
    files = {Path(m.__file__) for m in (cuts,live,live.ensemble,live.ensemble.center,job,
                fast,carry,live.robust,live.robust.method)}
    memory,_ = snapshots(slot//2,files)
    index = int(slot>=2)
    def source(player,arm,shift,h,r):
        return player,arm,shift,h,r
    def actions(player,h,inputs):
        s,p,t,j,r,_ = by_request[id(inputs[-1])]
        u = commands(*inputs,memory[p['card']['id'],j])
        n = min(46,len(p['actions'])-t,r.get('recovery',t+46)-t)
        np.testing.assert_array_equal(u[index,:n],np.asarray(p['actions'])[t:t+n,:5])
        return u
    by_request = {}
    original = cuts.cases
    def cases(slot,files):
        for row in original(slot,files):
            by_request[id(row[4])] = row
            yield row
    def save(path,d):
        for f in files|{Path(__file__)}:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    # The generic runner checks the first command group, so send the factual
    # group first and preserve its order in the artifact.
    def ordered(*args):
        u = actions(*args)
        if index:
            u[[0,1]] = u[[1,0]]
        return u
    with patch.object(cuts,"cases",cases), patch.multiple(job,ROOT=ROOT,source=cuts,requests=source,commands=ordered,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
