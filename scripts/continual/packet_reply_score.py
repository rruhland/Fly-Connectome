"""CL1574. Confirm direct saves on identical prefixes and score subsequent play."""
from pathlib import Path
from time import process_time

import numpy as np

from . import packet_reply as study, packet_gate_games_score as score
from .packet_reply import ROOT,TAPE,PROOF,STREAMS,digest,fresh,gate


def checked(tape,proof,files):
    from scripts.experimental import tt1188_switch_witness as witness
    files.update((tape,proof,Path(witness.__file__)))
    games,records = map(fresh._read,(tape,proof))
    assert all(digest(p)==h for d in (games,records) for p,h in d['pins'].items())
    for g,rows in zip(games['games'],records['proofs'],strict=True):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        assert g['returns']==g['points'][-1]['closing_count']==len(g['requests'])-1
        for p,r in zip(g['points'],rows,strict=True):
            assert witness.digest_json(p['events'])==r['events']
            assert witness.digest_json(p['placements'])==r['placements']
            assert p['closing_count']==r['count']['closing']
    return games['games']


def audit(games,starts):
    fires = {}
    for i,(g,(gain,n)) in enumerate(zip(games,starts,strict=True)):
        obs = [o for p in g['points'] for o in p['obs']]
        times = [v for p in g['points'] for v in p['times']]
        for j,r in enumerate(g['requests']):
            v = r['revision']
            assert gain.read()==v['gain'] and n==r['history']
            t = r['tick']
            if v['length']<=4:
                check = v['check']
                fires[i,j] = dict(**check,leg=j,game=i,first=4 if check['selected'] else None,
                    won=j<g['returns'],ms=(np.asarray(times[t+4])/1.e6).tolist())
            if 'later' in v:
                at = v['learned_at']
                k,label = gate.cal.cam.measurement([o[1] for o in obs[t:t+at+1]])
                np.testing.assert_array_equal(v['later'],label)
                assert k==at and at>4
                gain.update(v['weight']*np.asarray(v['delta']),label-r['choice']['f'])
                n += 1
        assert g['history']==n
    return fires


def run():
    start = process_time()
    modules = (study,score,score.revision,score.revision.checks,score.revision.checks.earlier,
               score.history,gate,gate.cal)
    transfer = gate.ROOT/'transfer.json.gz'
    files = {Path(__file__),transfer,*[Path(m.__file__) for m in modules]}
    original = checked(TAPE,PROOF,files)
    old = [original[i] for i in STREAMS]
    new = checked(ROOT/'practice/live-0.json.gz',ROOT/'practice/replay-0.json',files)
    starts = study.history(original)
    priors = [[n,g.cross,g.norm] for g,n in starts]
    records = audit(new,starts)
    comparison = score.compare(old,new,records)
    evidence = fresh._read(transfer)
    assert all(digest(p)==h for p,h in evidence['pins'].items())
    cases = {r['game']:r for r in evidence['rows'] if r['panel']==1102 and r['scores']['frozen']['selected']}
    assert tuple(sorted(cases))==STREAMS
    for i,(a,b,row) in enumerate(zip(old,new,comparison['rows'],strict=True)):
        case = cases[STREAMS[i]]
        assert row['direct'] and row['read']==4 and row['leg']==case['leg']
        assert row['gains'][0]==row['gains'][1]
        assert row['won']==[case['wins'][0][k] for k in (0,2)]
        assert records[i,row['leg']]['distance']==case['scores']['frozen']['distance']
        for game,k in ((a,0),(b,2)):
            request = game['requests'][row['leg']]
            tick = request['tick']
            n = min(case['steps'][k],request.get('recovery',tick+46)-tick)
            issued = np.array([u[:5] for p in game['points'] for u in p['actions']])
            np.testing.assert_array_equal(issued[tick:tick+n],case['rates'][k][:n])
    stats = []
    for games in (old,new):
        summary = score.revision.checks.statistics(games)
        summary['blocks'] = [sum(summary['scores'])]
        summary['motion'] = score.history.motion([p for g in games for p in g['points']])
        stats.append(summary)
    costs = [ROOT/f'cpu-{slot}.txt' for slot in (0,4)]
    files.update(costs)
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}
    result = dict(stats=stats,contrast=comparison,checks=list(records.values()),priors=priors,pins=pins,
                  cpu=sum(float(p.read_text()) for p in costs),score_cpu=process_time()-start)
    fresh._write(ROOT/'results.json',result)
    print(comparison,result['checks'],result['cpu'],result['score_cpu'])


if __name__=='__main__':
    run()
