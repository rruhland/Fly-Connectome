"""CL682. Check exposure counts and outcome order as well as native play."""
from pathlib import Path
from time import process_time
from . import follow_games_score as proof,outcome_motor as job
from .outcome_motor import ROOT,ROLES,live
from .follow_games_score import compare,_read,_write,digest


def counts(games,role):
    wins = misses = 0
    for g in games:
        if role=='reset':
            wins = misses = 0
        for j,r in enumerate(g['requests']):
            assert r['resolved']==[misses,wins+j]
        wins += g['returns']
        misses += 1


def finish(path,d,trials):
    begin = process_time()
    files = {Path(job.__file__),Path(__file__),Path(proof.__file__),live.ROOT/'results.json'}
    old = _read(live.ROOT/'results.json')
    assert all(digest(k)==v for k,v in old['pins'].items())
    for k in ROLES:
        counts(trials[k],k)
    for i,k in enumerate(live.ROLES):
        src = live.ROOT/k/f'live-{i}.json.gz'
        files.add(src)
        games = _read(src)['games']
        assert [g['returns'] for g in games]==old['summary'][k]['scores']
        assert all(a['points'][0]['card']==b['points'][0]['card']
                   for a,b in zip(games,trials['carry'],strict=True))
        d['contrasts']['prior_'+k] = compare(trials['carry'],games)
    v = d['contrasts']
    d['passed'] = all(v[k]['passed'] for k in ('pooled','reset','prior_frozen','prior_carry')) and v['miss']['delta']>0
    d['pins'].update({str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})
    d['cpu'] += process_time()-begin
    print(d['passed'],{k:(r['delta'],r['halves'],r['without_best']) for k,r in v.items()})
    _write(path,d)


def report():
    import sys
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',live.panel.ALLOCATION,Path(witness.__file__)}
    files.update(Path(m.__file__) for m in (live,proof.audit,proof.review,proof.review.checks,
        proof.review.checks.audit,proof.review.checks.earlier,proof.review.checks.audit.audit,
        proof.review.checks.audit.timing))
    games = dict(rolling=proof.review.verify(live.panel.ROOT,'online',0,files)[0][:live.N])
    cpu = 0.
    for i,k in enumerate(ROLES):
        paths = [ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json']
        files.update(paths)
        d,record = map(_read,paths)
        for data in (d,record):
            assert all(digest(f)==v for f,v in data['pins'].items())
            cpu += data['cpu']
        games[k] = d['games']
        assert len(games[k])==live.N and d['role']==k
        for game,checks in zip(games[k],record['proofs'],strict=True):
            assert game['complete'] and game['points'][-1]['reason']=='arm_fault'
            assert game['returns']==game['points'][-1]['closing_count']
            assert len(game['requests'])==game['returns']+1
            for p,r in zip(game['points'],checks,strict=True):
                assert witness.digest_json(p['events'])==r['events']
                assert witness.digest_json(p['placements'])==r['placements']
                assert r['count']['closing']==p['closing_count']
        proof.count(games[k],k)
    results = {}
    for k,g in games.items():
        v = results[k] = proof.review.checks.statistics(g)
        for field in ('blocks','first','later'):
            del v[field]
        print(k,v['scores'],v['total'],v['median'],v['zeros'])
    contrasts = {k:compare(games['carry'],games[k]) for k in games if k!='carry'}
    assert contrasts['reset']['rows'][0]['change'] is None
    finish(ROOT/'results.json',dict(cpu=cpu+process_time()-begin,summary=results,contrasts=contrasts,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}),games)



if __name__=='__main__':
    report()
