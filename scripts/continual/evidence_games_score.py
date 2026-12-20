"""CL686. Compare new active players on the same panel with witness replays."""
from pathlib import Path
from time import process_time
import sys
from . import follow_games_score as proof,evidence_games as job
from .follow_games_score import compare,_read,_write,digest


def verify(root,roles,live,files,n,roster):
    from scripts.experimental import tt1188_switch_witness as witness
    files.update((root/'PROTOCOL.md',roster,Path(witness.__file__),Path(__file__)))
    files.update(Path(m.__file__) for m in (live,proof,proof.audit,proof.review,proof.review.checks,
        proof.review.checks.audit,proof.review.checks.earlier,proof.review.checks.audit.audit,
        proof.review.checks.audit.timing))
    games = {}
    cpu = 0.
    for i,k in enumerate(roles):
        paths = [root/k/f'live-{i}.json.gz',root/k/f'replay-{i}.json']
        files.update(paths)
        d,record = map(_read,paths)
        for data in (d,record):
            assert all(digest(f)==v for f,v in data['pins'].items())
            cpu += data['cpu']
        games[k] = d['games']
        assert len(games[k])==n and d['role']==k
        for game,checks in zip(games[k],record['proofs'],strict=True):
            assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
            assert game['returns']==game['points'][-1]['closing_count']
            assert len(game['requests'])==game['returns']+1
            for p,r in zip(game['points'],checks,strict=True):
                assert witness.digest_json(p['events'])==r['events']
                assert witness.digest_json(p['placements'])==r['placements']
                assert r['count']['closing']==p['closing_count']
    return games,cpu


def assess(games,key):
    results = {}
    for k,g in games.items():
        v = results[k] = proof.review.checks.statistics(g)
        for field in ('blocks','first','later'):
            del v[field]
        assert all(a['points'][0]['card']==b['points'][0]['card'] for a,b in zip(games[key],g,strict=True))
        print(k,v['scores'],v['total'],v['median'],v['zeros'])
    contrasts = {k:compare(games[key],g) for k,g in games.items() if k!=key}
    print({k:(v['delta'],v['halves'],v['without_best']) for k,v in contrasts.items()})
    return dict(summary=results,contrasts=contrasts)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(job.__file__)}
    games,cpu = verify(job.ROOT,job.ROLES,job.live,files,job.live.N,job.live.panel.ALLOCATION)
    results = assess(games,'paired')
    for role,runs in games.items():
        proof.count(runs,'frozen')
        views = [r['view'] for g in runs for r in g['requests']]
        assert len({v['covered'] for v in views})==1
        results['summary'][role].update(covered=views[0]['covered'],at=[v.get('at') for v in views])
        if role!='hold':
            def commands(g):
                return [u for p in g['points'] for u in p['actions']]
            first = []
            for g,b in zip(runs,games['hold'],strict=True):
                tick = next(i for i,(u,v) in enumerate(zip(commands(g),commands(b))) if u!=v)
                assert tick==next(r['tick']+r['view']['at'] for r in g['requests'] if 'at' in r['view'])
                first.append(tick)
            results['summary'][role]['first_changed'] = first
    passed = all(t['passed'] for t in results['contrasts'].values())
    _write(job.ROOT/'results.json',dict(cpu=cpu+process_time()-begin,**results,passed=passed,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
