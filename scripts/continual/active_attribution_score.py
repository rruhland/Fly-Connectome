"""CL340. Audit native streaks, paired gains and timing of the first divergence."""
from pathlib import Path
from . import active_attribution as job,unassisted_score as score
from .active_attribution import ROOT,source,game,replay,_read,_write,digest


def first(a,b):
    assert a['points'][0]['card']==b['points'][0]['card']
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        for t,(u,v) in enumerate(zip(p['actions'],q['actions'])):
            assert p['obs'][t]==q['obs'][t]
            if u!=v:
                return [j,t]
        assert p['actions']==q['actions'] and p['events']==q['events']
    assert len(a['points'])==len(b['points'])
    return None


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),Path(job.__file__),Path(score.__file__),source.ROOT/'results.json',
             Path(__file__).with_name('active_attribution_replay.py')}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    prior = _read(source.ROOT/'results.json')
    assert all(digest(k)==v for k,v in prior['pins'].items())
    rows = []
    all_games = []
    cpu = 0.
    for i in range(4):
        a = ROOT/'outbound'/f'live-{i}.json.gz'
        b = ROOT/'outbound'/f'replay-{i}.json'
        old = source.ROOT/'outbound'/a.name
        files.update((a,b,old))
        data,proof,previous = map(_read,(a,b,old))
        for z in (data,proof):
            assert all(digest(k)==v for k,v in z['pins'].items())
            cpu += z['cpu']
        deck = _read(source.SOURCES[i//2](i%2))['deck']
        with job.context(i):
            replay.reissue(arm,data,deck,ready)
        for j,(g,h,cases) in enumerate(zip(data['games'],previous['games'],proof['proofs'],strict=True)):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for point,record in zip(g['points'],cases,strict=True):
                assert w.digest_json(point['events'])==record['events']
                assert w.digest_json(point['placements'])==record['placements']
                assert point['closing_count']==record['count']['closing']
            assert g['returns']==g['points'][-1]['closing_count']
            change = first(g,h)
            if j==0:
                # The first shot is matched. Its update may change the second shot in that game.
                if change is not None:
                    assert len(g["requests"])>=2 and len(h["requests"])>=2
                    assert change[0]>0 or change[1]>=g["requests"][1]["tick"]==h["requests"][1]["tick"]
            all_games.append(g)
            rows.append(dict(launch=g['points'][0]['card']['id'],group=i,first=change,
                       old=h['returns'],new=g['returns'],before=h['requests'][0]['estimate'],
                       after=g['requests'][0]['estimate']))
    stats = score.summary(all_games)
    stats.pop('passes')
    old = prior['sets'][-1]['outbound']
    assert old['scores']==[r['old'] for r in rows]
    saved = [r['launch'] for r in rows if r['new'] and not r['old']]
    lost = [r['launch'] for r in rows if r['old'] and not r['new']]
    delta = sum(r['new']-r['old'] for r in rows if r['group']!=3)
    passed = (old['zeros']>=stats['zeros']+2 and {3499,9880}<=set(saved)
              and stats['total']>old['total'] and delta>=0)
    return dict(cpu=cpu,stats=stats,rows=rows,saved=saved,lost=lost,other_delta=delta,passed=passed,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'],d['saved'],d['lost'],d['other_delta'])
    print(d['stats'])
