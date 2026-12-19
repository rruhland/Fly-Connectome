"""CL641. Verify active-game evidence, memory continuity and first changed command."""
from pathlib import Path
import sys
from time import process_time
from . import follow_games as job, drive_rally_score as audit
from .follow_games import ROOT,ROLES,N,panel,digest
from .drive_rally_score import review,compare,_read,_write


def count(games,k):
    n = 0
    for g in games:
        if k=='reset':
            n = 0
        for r in g['requests']:
            assert n==r['history']
            if k!='frozen':
                end = sum(len(p['actions']) for p in g['points'])
                steps = min(46,r.get('recovery',end)-r['tick'])
                assert steps>=1
                n += steps*(steps-1)//2*5
        assert g['history']==n


def report():
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',panel.ALLOCATION,Path(__file__)}
    files.update(Path(m.__file__) for m in (job,audit,review,witness,review.checks,
                    review.checks.audit,review.checks.earlier,review.checks.audit.audit,review.checks.audit.timing))
    games,summary = {},{}
    cpu = 0.
    games['rolling'] = review.verify(panel.ROOT,'online',0,files)[0][:N]
    for i,k in enumerate(ROLES):
        paths = [ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json']
        files.update(paths)
        d,proof = map(_read,paths)
        for obj in (d,proof):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
        g = games[k] = d['games']
        assert len(g)==N and d['role']==k
        for game,proofs in zip(g,proof['proofs'],strict=True):
            assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
            assert game['returns']==game['points'][-1]['closing_count']
            assert len(game['requests'])==game['returns']+1
            for p,r in zip(game['points'],proofs,strict=True):
                assert witness.digest_json(p['events'])==r['events']
                assert witness.digest_json(p['placements'])==r['placements']
                assert r['count']['closing']==p['closing_count']
        count(g,k)
    for k,g in games.items():
        result = summary[k] = review.checks.statistics(g)
        result.pop('blocks')
        result.pop('first')
        result.pop('later')
        print(k,result['scores'],result['total'],result['median'],result['zeros'])
    contrasts = {k:compare(games['carry'],games[k]) for k in games if k!='carry'}
    assert contrasts['reset']['rows'][0]['change'] is None
    print({k:(c['delta'],c['without_best'],c['halves'],c['passed']) for k,c in contrasts.items()})
    passed = all(contrasts[k]['passed'] for k in ('reset','frozen'))
    _write(ROOT/'results.json',dict(cpu=cpu+process_time()-start,summary=summary,contrasts=contrasts,
           passed=passed,pretraining=contrasts['cold']['passed'],
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
