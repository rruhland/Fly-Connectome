"""CL647. Validate shared memory transitions and compare six-game suffixes."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import interleaved_play as job,follow_games_score as controls
from .interleaved_play import ROOT,ROLES,CONTROL,PREFIX,worker,digest
from .follow_games_score import review,compare


def retention(control,scores):
    median = float(np.median(scores))
    passed = all(sum(v)>=.8*sum(control) and v.count(0)<=control.count(0) for v in scores)
    return dict(pooled_median=median,passed=bool(passed and median>=np.median(control)))


def count(games,n):
    for game in games:
        for r in game['requests']:
            assert r['history']==n
            end = sum(len(p['actions']) for p in game['points'])
            steps = min(46,r.get('recovery',end)-r['tick'])
            assert steps>=1
            n += steps*(steps-1)//2*5
        assert game['history']==n


def report():
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    begin = process_time()
    old = job.drop.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',old,job.live.ROOT/'results.json',CONTROL}
    files.update(Path(m.__file__) for m in (job,job.drop,controls,controls.audit,review,witness,
        review.checks,review.checks.audit,review.checks.earlier,review.checks.audit.audit,
        review.checks.audit.timing,job.audit.clock,job.audit.margin))
    control = worker._read(CONTROL)['games']
    reference = worker._read(old)['rows']
    bank = job.warm(files)
    baseline = [g['returns'] for g in control[PREFIX:]]
    rows,series,cpu = [],[],0.
    for i,role in enumerate(ROLES):
        state,drop,d = job.transition(bank,i,files)
        path = job.drop.ROOT/f'carry-{i}.json.gz'
        held = job.audit.REFERENCE/f'aligned-{i}.json.gz'
        files.update((path,held))
        still,_ = job.audit.check.audit.load(held)
        prior,_ = job.audit.check.audit.load(path)
        for source in (still,prior):
            assert all(d[k]==source[k] for k in ('profile_sha256','case','release','rig','condition','survey','twist'))
            job.audit.check.audit.inputs(source,d)
        drop['early'] = job.audit.clock.early(d['record'],drop['motion'])
        if drop['before_contact']:
            a,b = job.audit.readings(d),job.audit.readings(still)
            n = min(len(a),len(b))
            impact = min(drop['first_contact_s'],reference[i]['aligned']['first_contact_s'])
            drop['timing'] = job.audit.margin.timing(a[:n],b[:n],job.audit.source.job.clock(drop['motion']),int(impact*1.e9))
        paths = [ROOT/role/f'live-{i}.json.gz',ROOT/role/f'replay-{i}.json']
        files.update(paths)
        data,proof = map(worker._read,paths)
        for obj in (data,proof,d):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
        games = data['games']
        assert len(games)==len(control) and data['role']==role
        for g,checks in zip(games,proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            assert g['returns']==g['points'][-1]['closing_count']==len(g['requests'])-1
            for p,z in zip(g['points'],checks,strict=True):
                assert witness.digest_json(p['events'])==z['events']
                assert witness.digest_json(p['placements'])==z['placements']
                assert z['count']['closing']==p['closing_count']
        for g,h in zip(games[:PREFIX],control[:PREFIX],strict=True):
            assert review.checks.earlier.first(g,h) is None
            assert g['history']==h['history'] and g['requests']==h['requests']
        after = games[PREFIX:]
        count(after,control[PREFIX-1]['history']+state.n)
        summary = review.checks.statistics(after)
        summary.pop('blocks')
        diff = compare(after,control[PREFIX:])
        rows.append(dict(drop=drop,before=reference[i]['carry']['flights'],table=summary,diff=diff))
        series.append(summary['scores'])
        print(i,drop['flights'],summary['scores'],summary['total'],summary['zeros'])
    outcome = retention(baseline,series)
    print(baseline,outcome)
    worker._write(ROOT/'results.json',dict(rows=rows,baseline=baseline,**outcome,cpu=cpu+process_time()-begin,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()
