"""CL385. Replay a factual optical stream and retain entering memory separately."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import live_consensus as live,earned_vote_trials as prior,center_panel_score as audit
from .earned_vote_trials import FOLDERS,trial,motor,_read,_write,digest

ROOT = Path('artifacts/cl385_consensus_carry')
ROLES = ('imitation','zero','carry','omit_last','first','last','wins','faults','unweighted','reverse')
TRANSFER = ('game1','game6','game12')


def state(m):
    return np.linalg.solve(m.memory.precision,m.memory.total)


def histories(files):
    files.update(Path(m.__file__) for m in (live,live.game,live.policy,live.robust,live.robust.method,
                  live.policy.table,audit,audit.audit,audit.audit.audit,prior,motor,motor.center,motor.job))
    files.add(Path(__file__))
    data = trial.load(live.ROOT/'robust'/'live-2.json.gz',files)
    player = motor.job.motor.Motor(False)
    learners = {k:live.robust.Robust() for k in ('carry','first','last','wins','faults')}
    learners['unweighted'] = live.policy.Stream('empirical')
    omit = np.zeros(2)
    def snapshot():
        z = {k:state(v) for k,v in learners.items()}
        return dict(**z,zero=np.zeros(2),omit_last=omit,reverse=-z['carry'])
    cuts = [snapshot()]
    notes = []
    for i,g in enumerate(data['games']):
        offers = iter(audit.audit.breakdown(g))
        requests = iter(g['requests'])
        offset = 0
        for p in g['points']:
            for j in range(p['offers']):
                req = next(requests)
                offer = next(offers)
                assert offer['leg']==j and offer['launch']==p['card']['id']
                t = req['tick']-offset
                _,x,q,ref = p['obs'][t]
                f,d = live.policy.table.forecast(player,dict(x=x,q=q,ref=ref))
                np.testing.assert_array_equal(state(learners['carry']),req['estimate'])
                assert learners['carry'].memory.n==req['history']
                track = [v[1] for v in p['obs'][t:t+46]]
                reading = live.game.game.motor.cam.measurement(track)
                note = dict(game=i,id=offer['launch'],leg=j,legal=offer['legal'],seen=reading is not None)
                if reading is not None:
                    tick,label = reading
                    omit = state(learners['carry'])
                    learners['last'] = live.robust.Robust()
                    for k in ('carry','last','unweighted','wins' if offer['legal'] else 'faults'):
                        learners[k].write(f,d,label,None)
                    if not learners['first'].memory.n:
                        learners['first'].write(f,d,label,None)
                    note.update(tick=tick,prior=omit.tolist(),after=state(learners['carry']).tolist())
                notes.append(note)
            offset += len(p['obs'])
        assert next(offers,None) is None and next(requests,None) is None
        assert learners['carry'].memory.n==g['history']
        cuts.append(snapshot())
    return cuts,notes,data['games']


def roles(slot):
    return ROLES+(TRANSFER if slot else ())


def cases(arm,slot,files):
    cuts,notes,games = histories(files)
    player = trial.actor.Player(arm,'imitate')
    m = motor.job.motor.Motor(False)
    shift = motor.job.load_shift()
    seen = {r['id'] for r in notes} if slot else set()
    for i,r,s in prior.inputs(files,slot,seen):
        ref = trial.job.initial(player,r)
        commands = [trial.job.commands(player,ref,player.z,0.)]
        req = r['req']
        t = req['tick']
        _,x,q,b = r['obs'][t]
        h = dict(x=x,q=q,ref=b)
        if slot:
            snapshot = dict(cuts[-1],**{'game'+str(k):cuts[k]['carry'] for k in (1,6,12)})
        else:
            snapshot = cuts[i]
            g = games[i]
            assert r['id']==g['points'][0]['card']['id']
            assert r['obs'][t]==g['points'][0]['obs'][g['requests'][0]['tick']]
        for k in roles(slot)[1:]:
            record = dict(req,estimate=snapshot[k].tolist())
            goals = motor.requests(m,arm,shift,h,record)
            u = motor.commands(m,h,goals)[5]
            if not slot and k=='carry':
                n = min(46,g['requests'][0].get('recovery',t+46)-t,len(g['points'][0]['actions'])-t)
                np.testing.assert_array_equal(u[:n],np.array(g['points'][0]['actions'])[t:t+n,:5])
            commands.append(u)
        yield i,s,r,np.stack(commands),[dict(snapshot={k:v.tolist() for k,v in snapshot.items()})]


def run(slot):
    def load(path):
        if path==ROOT/f'live-{slot}.json.gz':
            return _read(FOLDERS[slot]/'live-0.json.gz')
        return _read(path)
    with patch.multiple(trial,ROOT=ROOT,ROLES=roles(slot),ANGLES=[0.,0.],cases=cases,_read=load):
        trial.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
