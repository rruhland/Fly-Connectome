"""CL1426. Audit imported motor examples and subsequent complete native play."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np
from . import pitch_interruption as trial, interleaved_play_score as earlier, intercept_games_score as motion
from .pitch_interruption import ROOT,ROLES,PREFIX,live
from .follow_games_score import review,compare,_read,_write,digest


def slow(tape,scale):
    """Expand each completed transition into the older CL641 input layout."""
    moments = np.zeros((trial.H,9,9))
    count = 0
    previous = older = pos = ref = np.zeros(3)
    history = []
    for _,u,q in tape:
        current = np.array(q)/scale
        state = np.stack([current-ref,current-pos,previous,older])
        for h,(start,before,y) in enumerate(history[::-1][:trial.H],1):
            frame = np.vstack([(ref-start)/h,state[:3],before,y])
            moments[h-1] += frame@frame.T
            count += 3
        goal = np.asarray(u)/scale
        history.append((ref,state,goal-ref))
        older,previous = previous,goal-ref
        pos,ref = current,goal
    return moments,count


def proof(folder,i,k,files):
    from scripts.experimental import tt1188_switch_witness as witness
    paths = [folder/k/f'live-{i}.json.gz',folder/k/f'replay-{i}.json']
    files.update(paths)
    files.add(Path(witness.__file__))
    data,verify = map(_read,paths)
    for src in (data,verify):
        for path,h in src['pins'].items():
            assert digest(path)==h,path
            files.add(Path(path))
    assert data['role']==k and len(data['games'])==live.N
    for game,receipts in zip(data['games'],verify['proofs'],strict=True):
        assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
        assert game['returns']==game['points'][-1]['closing_count']==len(game['requests'])-1
        for p,r in zip(game['points'],receipts,strict=True):
            assert witness.digest_json(p['events'])==r['events']
            assert witness.digest_json(p['placements'])==r['placements']
            assert r['count']['closing']==p['closing_count']
    return data['games'],data['cpu']+verify['cpu']


def measure(games):
    summary = review.checks.statistics(games)
    summary.pop('blocks')
    summary['motion'] = motion.motion(games)
    return summary


def check_prefix(games,control):
    for g,h in zip(games[:PREFIX],control[:PREFIX],strict=True):
        assert review.checks.earlier.first(g,h) is None
        assert g['history']==h['history'] and g['requests']==h['requests']
        for p,r in zip(g['points'],h['points'],strict=True):
            assert p['actions']==r['actions'] and p['obs']==r['obs']


def main():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',live.panel.ALLOCATION}
    files.update(Path(m.__file__) for m in (trial,earlier,motion,motion.wrist,review,review.checks,
                review.checks.earlier,earlier.controls,earlier.controls.audit))
    files.add(Path(__file__).with_name('uninterrupted1426.py'))
    reference,_ = proof(live.ROOT,0,'carry',files)
    control,overhead = proof(ROOT,0,'carry',files)
    base = control[PREFIX:]
    baseline = measure(base)
    with patch.object(earlier.job,'CONTROL',ROOT/'carry/live-0.json.gz'):
        bank = earlier.job.warm(files)
    outcomes,records,cpu = {},{},overhead
    for i,role in enumerate(ROLES):
        games,c = proof(ROOT,i,role,files)
        cpu += c
        check_prefix(games,control)
        data,source = trial.tapes(role.split('_')[0],files)
        records.update(source)
        scale = np.rad2deg(bank.stride[1:4]) if role.endswith('_physical') else .87890625
        samples = 0
        stats = np.zeros((trial.H,9,9))
        for _,tape in data:
            target,n = slow(tape,scale)
            computed,k = trial.moments(tape,scale)
            np.testing.assert_allclose(target,computed,atol=1.e-10,rtol=1.e-10)
            assert n==k
            samples += n
            stats += target
        after = games[PREFIX:]
        earlier.count(after,control[PREFIX-1]['history']+samples)
        info = measure(after)
        change = compare(after,base)
        outcomes[role] = dict(info=info,comparison=change,samples=samples,
                              energy=float(np.trace(stats.sum(axis=0))),ids=[i for i,_ in data])
        print(role,info['scores'],info['total'],info['median'],info['zeros'],flush=True)
    keep = earlier.retention(baseline['scores'],[r['info']['scores'] for r in outcomes.values()])
    out = dict(baseline=baseline,archived=compare(control,reference),outcomes=outcomes,retention=keep,sources=records,cpu=cpu+process_time()-start,
               pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    _write(ROOT/'results.json',out)
    print(keep,out['cpu'])


if __name__=='__main__':
    main()
