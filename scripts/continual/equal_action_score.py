"""CL873. Recount native play, continuity of online updates and paired opening motion."""
from pathlib import Path
import sys
from time import process_time

from . import equal_action as job, motion_residual_score as prior

check = prior.check


def assess(results):
    scores = results['summary']
    positions = results['position']
    movement = results['movement']
    tests = {}
    for k in scores:
        a = prior.retention(scores[k],scores['baseline'],positions[k],positions['baseline'])
        a['whole'] = (movement[k]['position']['reversals_per_s'] <=
                      1.1*movement['baseline']['position']['reversals_per_s'])
        tests[k] = a
    for effect in results['contrasts'].values():
        changes = [r['delta'] for r in effect['rows']]
        effect.update(wins=sum(x>0 for x in changes),losses=sum(x<0 for x in changes))
        effect['passed'] = sum(changes)>=4 and effect['wins']>=2 and effect['without_best']>0
    return dict(tests=tests,passed=all(tests['paired'].values()) and
                all(c['passed'] for c in results['contrasts'].values()))


def report():
    from . import follow_games as live, evidence_games_score as audit
    from .second_encounter import worker,digest
    start = process_time()
    state = worker._read(job.STATE)
    assert {k:v for k,v in state.items() if k!='cpu'}==job.acquire()
    source = job.table.ROOT/'results.json'
    files = {Path(__file__),Path(job.__file__),job.STATE,source,Path(check.__file__),
             Path(check.motion.__file__),Path(job.table.job.__file__),Path(prior.__file__)}
    ref = worker._read(source)
    assert all(digest(k)==v for k,v in ref['pins'].items())
    old,_ = audit.verify(job.table.ROOT,job.table.ROLES,live,files,8,live.panel.ALLOCATION)
    new,cpu = audit.verify(job.ROOT,job.ROLES,live,files,8,live.panel.ALLOCATION)
    games = dict(baseline=old['baseline'],**new)
    for runs in games.values():
        audit.proof.count(runs,'carry')
        for game in runs:
            check.recount(game,state['ids'])
    d = audit.assess(games,'paired')
    d['openings'] = {k:check.openings(v) for k,v in games.items()}
    assert d['openings']['baseline']==ref['openings']['baseline']
    assert len({tuple((r['tick'],r['card']) for r in rows) for rows in d['openings'].values()})==1
    for field in ('position','reference'):
        d[field] = {k:prior.aggregate(v,field) for k,v in d['openings'].items()}
    d['movement'] = {k:check.movement(v) for k,v in games.items()}
    d.update(assess(d))
    for k in games:
        print(k,d['tests'][k],d['position'][k],d['movement'][k]['position']['reversals_per_s'])
    d['cpu'] = cpu+state['cpu']+process_time()-start
    print('Passed',d['passed'],'CPU',d['cpu'])
    worker._write(job.ROOT/'results.json',dict(
        **d,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    report()
