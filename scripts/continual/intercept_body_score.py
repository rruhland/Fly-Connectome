"""CL1065. Measure response recall and stroke transfer on the same starts."""
from pathlib import Path
from statistics import mean,median
import sys
import numpy as np
from time import process_time

from . import intercept_body as run,sample_games_score as prepared,intercept_games_score as play
from .intercept_body import ROOT,ROLES
from .sample_games_score import contrast,prior,digest,worker


def contrasts(stats,games,records):
    return {a+'_'+b:contrast(stats[a],stats[b],games[a],games[b])
            for a,b in [('fixed','rolling'),('fixed','reset'),('carry','fixed')]}


def commands(traces):
    values = []
    for segments in traces:
        speed,jerk,n = 0.,0.,0
        for segment in segments:
            rates = np.array([row[0] for row in segment])
            speed += np.sum(rates**2)
            jerk += np.sum((3600*np.diff(rates,n=2,axis=0))**2)
            n += len(rates)
        values.append([np.sqrt(speed/n),np.sqrt(jerk/speed)])
    return np.mean(values,axis=0).tolist()


def score(root,roles,deck,analyze,files):
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    start = process_time()
    files.update((root/'PROTOCOL.md',Path(__file__),deck))
    cards = worker._read(deck)['deck']['assessment']
    files.update(Path(m.__file__) for m in (run,prepared,prior,play,play.wrist,play.wrist.old,
                 play.wrist.shots,play.wrist.shots.audit,prior.original,prior.original.old,witness,
                 prior.motion,prior.review,prior.review.checks,prior.review.checks.audit,
                 prior.review.checks.earlier,prior.review.checks.audit.audit,prior.review.checks.audit.timing))
    games,records,stats,cpu = {},{},{},0.
    for i,k in enumerate(roles):
        paths = [root/k/f'live-{i}.json.gz',root/k/f'replay-{i}.json']
        files.update(paths)
        d,proof = map(worker._read,paths)
        assert d['role']==k
        for obj in (d,proof):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
            files.update(map(Path,obj['pins']))
        rec = records[k] = prior.audit(d,proof)
        seq = games[k] = d['games']
        assert all(a['points'][0]['card']==b['points'][0]['card']
                   for a,b in zip(games[roles[0]],seq,strict=True))
        assert [g['points'][0]['card'] for g in seq]==cards[:len(seq)]
        info = prior.review.checks.statistics(seq)
        info.pop('blocks')
        info['variation'] = prior.original.old.audit(seq,'rolling')
        info['command'] = commands(d['traces'])
        if info['variation']['counts'].get('replies'):
            info['play'] = play.motion(seq)
        else:
            # No opponent-delivered flight has a range when every opening fails.
            from unittest.mock import patch
            with patch.object(play.wrist,'describe',lambda g:dict(replies=0,misses=info['total'])):
                info['play'] = play.motion(seq)
        info['opening'] = {f:(median if f=='jerk' else mean)(r[f] for r in rec) for f in rec[0]}
        info['writes'] = sum('learned_at' in r['revision'] for g in seq for r in g['requests'])
        stats[k] = info
        print(k,info['scores'],info['total'],info['median'],info['zeros'],info['opening'],
              info['play']['speed_jerk_ratio'],info['writes'])
    result = dict(summaries=stats,records=records,contrasts=analyze(stats,games,records))
    result.update(cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(root/'results.json',result)
    for k,v in result['contrasts'].items():
        print(k,v['passed'],v['delta'],v['without_best'])
    print(result['cpu'])


if __name__=='__main__':
    score(ROOT,ROLES,run.deck.ALLOCATION,contrasts,set())
