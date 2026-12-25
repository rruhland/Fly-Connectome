"""CL1059. Check the physical witness and separate adaptation from prior use."""
from pathlib import Path
from statistics import mean,median
from time import process_time
import sys
import numpy as np

from . import body_games as run,drive_rally_score as original,motion_quality as motion
from .body_games import ROOT,ROLES,ORDER,source,game,digest,worker,PITCH
from .drive_rally_score import compare,review


def audit(d,proof):
    from scripts.experimental import tt1188_switch_witness as witness
    assert len(d['games'])==len(ORDER)
    series = []
    for i,(g,checks,log) in enumerate(zip(d['games'],proof['proofs'],d['traces'],strict=True)):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['returns']==g['points'][-1]['closing_count']
        gain = source.strength(ORDER[i])
        errors = []
        for p,z,trace in zip(g['points'],checks,log,strict=True):
            assert witness.digest_json(p['events'])==z['events']
            assert witness.digest_json(p['placements'])==z['placements']
            assert z['count']['closing']==p['closing_count']
            for u,(sent,est,center,back) in zip(p['actions'],trace,strict=True):
                np.testing.assert_array_equal(u[:5],np.clip(sent*gain,-.8,.8))
                if max(abs(np.array(sent)[PITCH]))>1.e-6:
                    errors.append(float(np.mean(abs(est-gain[PITCH]))))
        assert len(errors)>=4
        first = g['requests'][0]['tick']
        seq = [v for p in g['points'] for v in p['obs']][first:first+20]
        assert len(seq)==20
        joint = np.rad2deg([v[2][:5] for v in seq])
        metrics = motion.score(np.arange(len(seq))/60,joint,motion.AXES)['arm']
        series.append(dict(initial=mean(errors[:4]),fourth=errors[3],active=mean(errors),
                           turns=metrics['reversals'],jerk=metrics['jerk_per_speed'],path=metrics['path_deg']))
    review.feedback(d['games'],'online')
    return series


def grade(games,records,primary='carry'):
    summaries = {}
    for k,v in games.items():
        details = review.checks.statistics(v)
        details.pop('blocks')
        details['variation'] = original.old.audit(v,'rolling')
        details['by_four'] = [sum(details['scores'][i:i+4]) for i in range(0,len(v),4)]
        details['motion'] = {f:(median if f=='jerk' else mean)(r[f] for r in records[k])
                             for f in records[k][0]}
        summaries[k] = details
    diffs = {k:compare(games[primary],v) for k,v in games.items() if k!=primary}
    a = summaries[primary]
    checks = {k:a['total']>b['total'] and a['median']>=b['median'] and a['zeros']<=b['zeros']
              for k,b in summaries.items() if k!=primary}
    checks['early'] = a['by_four'][0]>summaries['table']['by_four'][0]
    checks['omit'] = min(diffs[k]['without_best'] for k in ('reset','table'))>0
    return dict(summaries=summaries,diffs=diffs,checks=checks,passed=all(checks.values()))


def main():
    from scripts.experimental import tt1188_switch_witness as witness
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),game.baseline.ALLOCATION}
    files.update(Path(m.__file__) for m in (run,game,original,original.old,witness,motion,review,
              review.checks,review.checks.audit,review.checks.earlier,review.checks.audit.audit,
              review.checks.audit.timing))
    games,records,cpu = {},{},0.
    for i,k in enumerate(ROLES):
        paths = [ROOT/k/f'live-{i}.json.gz',ROOT/k/f'replay-{i}.json']
        files.update(paths)
        d,proof = map(worker._read,paths)
        assert d['role']==k
        for obj in (d,proof):
            assert all(digest(f)==v for f,v in obj['pins'].items())
            cpu += obj['cpu']
            files.update(map(Path,obj['pins']))
        records[k] = audit(d,proof)
        games[k] = d['games']
        assert all(a['points'][0]['card']==b['points'][0]['card']
                   for a,b in zip(games[ROLES[0]],games[k],strict=True))
    result = grade(games,records)
    result.update(records=records,cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    worker._write(ROOT/'results.json',result)
    for k,v in result['summaries'].items():
        print(k,v['scores'],v['total'],v['median'],v['zeros'],v['motion'])
    print(result['checks'],result['cpu'])


if __name__=='__main__':
    main()
