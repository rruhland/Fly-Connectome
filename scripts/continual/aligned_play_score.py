"""CL1584. Audit per-game gain restoration, first action and later receipts."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import aligned_play as study, crossing_games_score as history
from .aligned_play import ROOT,PANELS,N,fresh,digest

revision = history.revision
MATCHED = ROOT.parent/'cl1580_aligned_pair/trials.json.gz'


def checked(path,files):
    files.add(path)
    data = fresh._read(path)
    assert all(digest(p)==h for p,h in data['pins'].items())
    return data


def verify(games,records):
    from scripts.experimental import tt1188_switch_witness as witness
    for g,proof in zip(games,records,strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['returns']==g['points'][-1]['closing_count']==len(g['requests'])-1
        for p,r in zip(g['points'],proof,strict=True):
            assert witness.digest_json(p['events'])==r['events']
            assert witness.digest_json(p['placements'])==r['placements']
            assert p['closing_count']==r['count']['closing']


def cohort(panel,files):
    _,tape = PANELS[panel]
    old = checked(tape,files)['games'][:N]
    if panel==914:
        proofs = {}
        for i in range(4):
            for r in checked(tape.parents[1]/f'proof-{i}.json',files)['rows']:
                if 0 in r['roles']:
                    proofs[r['i']] = r['proof']
        verify(old,[proofs[i] for i in range(N)])
    else:
        verify(old,checked(tape.with_name('replay-0.json'),files)['proofs'][:N])
    folder = ROOT/str(panel)
    live = checked(folder/'live-0.json.gz',files)
    new = live['games']
    assert len(new)==len(old)==N and live['role']==str(panel)
    verify(new,checked(folder/'replay-0.json',files)['proofs'])
    return old,new


def rows_for(panel,old,new,trials):
    starts = study.history(old)
    rows = []
    for i,(a,b,(gain,n)) in enumerate(zip(old,new,starts,strict=True)):
        p = a['points'][0]
        assert len(a['points'])==1
        first = revision.checks.earlier.first(a,b)
        eligible = [j for j,r in enumerate(a['requests']) if j and r['revision']['length']>4]
        selected = []
        row = dict(panel=panel,game=i,id=p['card']['id'],scores=[a['returns'],b['returns']],
                   delta=b['returns']-a['returns'],before=[n,gain.cross,gain.norm])
        obs = [o[1] for pt in b['points'] for o in pt['obs']]
        for j,r in enumerate(b['requests']):
            v = r['revision']
            assert v['gain']==gain.read() and r['history']==n
            if v['aligned']:
                selected.append(j)
            if 'later' in v:
                t,at = r['tick'],v['learned_at']
                k,x = fresh.job.revise.cam.measurement(obs[t:t+at+1])
                assert at==k and at>4
                np.testing.assert_array_equal(v['later'],x)
                gain.update(v['weight']*np.asarray(v['delta']),x-r['choice']['f'])
                n += 1
        assert selected==eligible[:1] and b['history']==n
        if not selected:
            assert first is None and row['delta']==0
            rows.append(row)
            continue
        j, = selected
        r,s = a['requests'][j],b['requests'][j]
        tick = r['tick']
        assert first==[0,tick] and tick==s['tick'] and r['choice']==s['choice']
        assert r['revision']['gain']==s['revision']['gain']
        trial = trials[panel,i,j]
        assert trial['id']==row['id']
        paid = [g['returns']>j for g in (a,b)]
        assert paid==trial['wins'][0]
        for k,(game,request) in enumerate(((a,r),(b,s))):
            acts = np.array(game['points'][0]['actions'])[:,:5]
            length = min(len(acts)-tick,trial['steps'][k],request.get('recovery',tick+46)-tick)
            np.testing.assert_array_equal(acts[tick:tick+length],trial['rates'][k][:length])
        row.update(leg=j,tick=tick,forecast=r['choice']['f'],paid=paid,
            next=[g['returns']>j+1 for g in (a,b)],
            later=[max(0,g['returns']-j-2) for g in (a,b)],
            ms=[(np.asarray(g['points'][0]['times'][tick])/1.e6).tolist() for g in (a,b)])
        if all(paid):
            fa,fb = [np.asarray(g['requests'][j+1]['choice']['f']) for g in (a,b)]
            row['next_forecast'] = (fb-fa).tolist()
            if all(len(g['points'][0]['placements']['delivered'])>j+1 for g in (a,b)):
                balls = [g['points'][0]['placements']['delivered'][j+1]['near_bounce']['ball'] for g in (a,b)]
                row['next_bounce_mm'] = float(1000*np.linalg.norm(np.subtract(*balls)[:2]))
        # Secondary diagnostic. Award sequences differ only once the shorter rally ends.
        if row['delta']:
            row['first_award_delay'] = min(row['scores'])-j
        assert row['delta']==sum(int(row[k][1])-int(row[k][0]) for k in ('paid','next','later'))
        rows.append(row)
    return rows


def contrast(rows):
    played = [r for r in rows if 'leg' in r]
    delta = np.array([r['delta'] for r in rows])
    scores = np.array([r['scores'] for r in rows])
    dist = [r['next_bounce_mm'] for r in played if 'next_bounce_mm' in r]
    return dict(n=len(rows),active=len(played),totals=scores.sum(0).tolist(),
        medians=np.median(scores,axis=0).tolist(),longer=int(sum(delta>0)),shorter=int(sum(delta<0)),
        net=int(delta.sum()),trimmed=int(delta.sum()-max(0,delta.max())),
        saves=sum(r['paid']==[False,True] for r in played),
        losses=sum(r['paid']==[True,False] for r in played),
        next_gained=sum(r['next']==[False,True] for r in played),
        next_lost=sum(r['next']==[True,False] for r in played),
        bounce_median_mm=float(np.median(dist)) if dist else None,
        **{k:np.sum([r[k] for r in played],axis=0).tolist() for k in ('paid','next','later')})


def metrics(series):
    games = revision.checks.statistics(series)
    games.pop('blocks')
    games['motion'] = history.motion([p for g in series for p in g['points']])
    return games


def run():
    from scripts.experimental import tt1188_switch_witness as witness
    start = process_time()
    modules = (study,witness,revision,revision.checks,revision.checks.earlier,history,
               revision.checks.audit,revision.checks.audit.timing)
    files = {Path(__file__),*[Path(m.__file__) for m in modules]}
    trials = {(r['panel'],r['game'],r['leg']):r for r in checked(MATCHED,files)['rows']}
    pairs,stats,rows = [[],[]],{},[]
    costs = []
    for panel in PANELS:
        old,new = cohort(panel,files)
        group = rows_for(panel,old,new,trials)
        stats[str(panel)] = contrast(group)
        pairs[0].extend(old)
        pairs[1].extend(new)
        rows.extend(group)
        costs.extend(ROOT/f'cpu-{panel}-{k}.txt' for k in (0,4))
    stats['all'] = contrast(rows)
    games = list(map(metrics,pairs))
    files.update(costs)
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    result = dict(stats=stats,rows=rows,metrics=games,pins=pins,
                  cpu=sum(float(p.read_text()) for p in costs),score_cpu=process_time()-start)
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(stats,result['cpu'],result['score_cpu'])


if __name__=='__main__':
    run()
