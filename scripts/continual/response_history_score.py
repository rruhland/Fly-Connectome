"""CL634. Reconstruct sensory beliefs and score independently replayed games."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import response_history as job, drive_rally_score as audit
from .response_history import ROOT,ROLES,old,motor,digest
from .drive_rally_score import review,compare,tracking,_read,_write


def verify_observer(d):
    limits = motor.engine.motor.Motor(False).limits
    stride,lo,hi = limits[:,:5]
    obs = job.History(limits,d['role'])
    for g,paths in zip(d['games'],d['traces'],strict=True):
        if d['role']=='forget':
            obs.counts.fill(0.)
        for p,path in zip(g['points'],paths,strict=True):
            obs.start(np.array(p['obs'][0][3][:5]))
            # Repeat the public one-step observation update. The posterior and
            # stored counts depend on the sent request, not the desired target.
            for (_,_,q,_),(_,gain,sent,center,_) in zip(p['obs'],path,strict=True):
                now = motor.encoder(q[:5])
                prior = obs.prior()
                if obs.last is not None:
                    e = (now-obs.last-np.clip(obs.refs-obs.last,-.045,.045))/.006
                    score = -np.log1p(e*e).sum(1)
                    obs.weight *= np.exp(score-score.max())
                    obs.weight /= obs.weight.sum()
                obs.last = now
                assert gain==motor.GRID[obs.weight.argmax()]
                expected = obs.weight@obs.refs
                np.testing.assert_array_equal(expected,center)
                previous = obs.moving
                obs.moving = bool(np.any(np.abs(sent)>1.e-6))
                if obs.moving:
                    incoming = .02*prior
                    obs.weight = .98*obs.weight+incoming
                    obs.refs += (incoming/obs.weight)[:,None]*(expected-obs.refs)
                if previous:
                    post = (obs.weight-.02*prior)/.98 if obs.moving else obs.weight
                    obs.counts += np.maximum(0.,post)
                obs.refs = np.clip(obs.refs+stride*np.clip(motor.GRID[:,None]*sent,-.8,.8),lo,hi)
    assert d['openings']==obs.openings
    return obs.counts.tolist()


def report():
    from scripts.experimental import tt1188_switch_witness as witness
    start = process_time()
    files = {ROOT/'PROTOCOL.md',old.baseline.ALLOCATION,Path(__file__),motor.engine.motor.BANK}
    files.update(Path(m.__file__) for m in (job,old,audit,audit.old,review,witness,review.checks,
                    review.checks.audit,review.checks.earlier,review.checks.audit.audit,review.checks.audit.timing))
    games,summary = {},{}
    cpu = 0.
    for root,roles in ((ROOT,ROLES),(old.ROOT,old.ROLES)):
        for i,k in enumerate(roles):
            if k=='informed':
                continue
            paths = [root/k/f'live-{i}.json.gz',root/k/f'replay-{i}.json']
            files.update(paths)
            d,proof = map(_read,paths)
            for obj in (d,proof):
                assert all(digest(f)==v for f,v in obj['pins'].items())
                if root==ROOT:
                    cpu += obj['cpu']
            g = games[k] = d['games']
            assert len(g)==old.N and d['role']==k
            for game,proofs in zip(g,proof['proofs'],strict=True):
                assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
                assert game['returns']==game['points'][-1]['closing_count']
                for p,r in zip(game['points'],proofs,strict=True):
                    assert witness.digest_json(p['events'])==r['events']
                    assert witness.digest_json(p['placements'])==r['placements']
                    assert r['count']['closing']==p['closing_count']
            review.feedback(g,'online')
            result = summary[k] = review.checks.statistics(g)
            result.pop('blocks')
            result.update(variation=audit.old.audit(g,'rolling'),tracking=tracking(g,d['traces']))
            if root==ROOT:
                result['last_counts'] = verify_observer(d)
            print(k,result['scores'],result['total'],result['median'],result['zeros'],flush=True)
    contrasts = {k:compare(games['history'],g) for k,g in games.items() if k!='history'}
    passed = all(contrasts[k]['passed'] for k in (*ROLES[1:],'reset'))
    print(passed)
    _write(ROOT/'results.json',dict(cpu=cpu+process_time()-start,summary=summary,contrasts=contrasts,
        passed=passed,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
