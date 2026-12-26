"""CL1558. Complete-game replay checks and timing at genuine command changes."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import crossing_games as study, live_revision_score as revision
from .crossing_games import ROOT, DECK, digest, fresh


def check_games(files):
    from scripts.experimental import tt1188_switch_witness as witness
    files.update((Path(witness.__file__),DECK,ROOT/'sources.json.gz'))
    allocation = fresh._read(DECK)
    for pins in (allocation['pins'],fresh._read(ROOT/'sources.json.gz')):
        assert all(digest(p)==h for p,h in pins.items())
    games = []
    for i,role in enumerate(study.ROLES):
        paths = (ROOT/role/f'live-{i}.json.gz', ROOT/role/f'replay-{i}.json')
        files.update(paths)
        live,replay = map(fresh._read,paths)
        assert all(digest(p)==h for d in (live,replay) for p,h in d['pins'].items())
        assert live['role']==role
        series = live['games']
        assert len(series)==study.assignment.N
        for card,g,proofs in zip(allocation['deck']['assessment'],series,replay['proofs'],strict=True):
            assert card==g['points'][0]['card'] and g['complete']
            assert g['points'][-1]['reason']=='arm_fault' and len(g['requests'])==g['returns']+1
            for p,proof in zip(g['points'],proofs,strict=True):
                assert witness.digest_json(p['events'])==proof['events']
                assert witness.digest_json(p['placements'])==proof['placements']
                assert p['closing_count']==proof['count']['closing']
            assert g['returns']==g['points'][-1]['closing_count']
        games.append(series)
    return games


def motion(points):
    """L1 path and rate variation over consecutive reads, without joining points."""
    ticks = 0
    sums = np.zeros((3,5))
    for p in points:
        q = np.asarray([row[2][:5] for row in p['obs']])
        u = np.array(p['actions'])[:,:5]
        ticks += len(q)-1
        v = np.diff(q,axis=0)
        sums += [abs(np.diff(u,axis=0)).sum(0),60*abs(np.diff(v,axis=0)).sum(0),abs(v).sum(0)]
    assert ticks>0
    return dict(intervals=ticks,sums=sums.tolist(),per_100=(100*sums.sum(1)/ticks).tolist())


def statistics(games):
    d = revision.checks.statistics(games)
    d['blocks'] = [sum(d['scores'][i:i+4]) for i in (0,4)]
    d['opponent_options'] = dict(Counter(str(x) for x in d.pop('choice')))
    d['third'] = sum(n>=3 for n in d['scores'])
    d['short'] = revision.feedback(games,'online')
    d['motion'] = motion([p for g in games for p in g['points']])
    return d


def actions(games):
    edits = []
    missing = 0
    for g in games:
        # There were no replacement feeds in this panel. Game and point clocks agree.
        p, = g['points']
        for leg,r in enumerate(g['requests']):
            center = r['revision'].get('center')
            if center is None or center['cut'] is None:
                missing += 1
                continue
            changed = center['changed']
            if not changed:
                continue
            tick = r['tick']
            assert min(changed)>=center['at']>4
            assert tick+max(changed)<r.get('recovery',len(p['obs']))
            edits.append(dict(id=p['card']['id'],leg=leg,tick=tick+min(changed),count=len(changed),
                              won=leg<g['returns'],mm=center['cut']['mm'],
                              time_ms=(np.array(p['times'][tick+center['at']])/1.e6).tolist()))
    return edits,missing


def contrast(left,right):
    matched = [[],[]]
    rows = []
    for a,b in zip(left,right,strict=True):
        p, = a['points']
        q, = b['points']
        row = dict(id=p['card']['id'],unchanged=a['returns'],toward=b['returns'],
                   gain=b['returns']-a['returns'])
        diff = revision.checks.earlier.first(a,b)
        if diff:
            _,at = diff
            leg = max(i for i,r in enumerate(b['requests']) if r['tick']<=at)
            ra,rb = a['requests'][leg],b['requests'][leg]
            assert ra['tick']==rb['tick'] and p['obs'][:at+1]==q['obs'][:at+1]
            within = at-rb['tick']
            center = rb['revision'].get('center',{})
            direct = within in center.get('changed',[])
            assert direct or (within==4 and rb['revision']['changed'])
            row.update(leg=leg,read=within,direct=direct,
                       gains=[r['revision']['gain'] for r in (ra,rb)],
                       won=[leg<g['returns'] for g in (a,b)])
            if direct:
                assert not ra['revision']['changed'] and not rb['revision']['changed']
                assert ra['choice']['f']==rb['choice']['f'] and ra['choice']['key']==rb['choice']['key']
                k = rb['tick']+center['at']
                before = np.array(p['actions'])[k:k+9,:5]
                after = np.array(q['actions'])[k:k+9,:5]
                np.testing.assert_array_equal(after,np.clip(before+np.array(center['edit'])[:9],-.8,.8))
            end = min(at+21,len(p['obs']),len(q['obs']))
            for windows,point in zip(matched,(p,q),strict=True):
                windows.append({name:point[name][at-1:end] for name in ('obs','actions')})
        rows.append(row)
    delta = sum(r['gain'] for r in rows)
    return dict(rows=rows,total=delta,without_best=delta-max(0,max(r['gain'] for r in rows)),
                common_motion=list(map(motion,matched)))


def run():
    start = process_time()
    files = {Path(m.__file__) for m in (study,revision,revision.checks,revision.checks.earlier,
                                         revision.checks.audit,revision.checks.audit.timing)}
    files.add(Path(__file__))
    left,right = check_games(files)
    stats = [statistics(g) for g in (left,right)]
    comparison = contrast(left,right)
    edits,missing = actions(right)
    times = np.array([r['time_ms'] for r in edits])
    latency = dict(median=np.median(times,axis=0).tolist(),over=(times>1000/60).sum(0).tolist(),
                   maximum=times.max(0).tolist())
    costs = [ROOT/f'cpu-{i}.txt' for i in (0,1,4,5)]
    files.update(costs)
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    result = dict(stats=stats,comparison=comparison,edits=edits,missing=missing,latency=latency,
                  cpu=sum(float(p.read_text()) for p in costs),score_cpu=process_time()-start,pins=pins)
    fresh._write(ROOT/'results.json',result)
    print(comparison,latency,result['cpu'],result['score_cpu'])


if __name__=='__main__':
    run()
