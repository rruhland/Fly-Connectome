"""CL348. Compare complete center-control games with ordinary and frozen memory."""
from pathlib import Path
from . import center_play as job,active_attribution_score as prior
from .center_play import ROOT,ROLES,source,replay,digest,_read,_write


def compare(games,other,matched=False):
    rows = []
    for i,(g,h) in enumerate(zip(games,other,strict=True)):
        first = prior.first(g,h)
        if matched and i%4==0 and first is not None:
            assert first[0]>0 or first[1]>=g['requests'][1]['tick']==h['requests'][1]['tick']
        rows.append(dict(id=g['points'][0]['card']['id'],delta=g['returns']-h['returns'],first=first,
                         new=g['returns'],old=h['returns']))
    gains = [v['delta'] for v in rows]
    return dict(delta=sum(gains),without_best=sum(gains)-max(0,max(gains)),
             groups=[sum(gains[:8]),sum(gains[8:])],saved=[v['id'] for v in rows if v['new'] and not v['old']],
             displaced=[v['id'] for v in rows if v['old'] and not v['new']],rows=rows)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    from scripts.experimental import tt462_streak_witness as feed
    files = {Path(__file__),Path(job.__file__),Path(prior.__file__),Path(prior.score.__file__),
              Path(__file__).with_name('center_replay.py'),source.ROOT/'results.json',prior.ROOT/'results.json'}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    pool,raw = feed.measured()
    feeds_digest = digest(feed.motor.G.FEEDS)
    seen = set()
    controls = {}
    for i in range(4):
        case = job.motor.job.ROOT/f'case-{i}.json.gz'
        files.add(case)
        seen.update(r['id'] for r in _read(case)['rows'])
    for role,path in [('outbound',source.ROOT),('separate',prior.ROOT)]:
        old = _read(path/'results.json')
        assert all(digest(k)==v for k,v in old['pins'].items())
        controls[role] = []
        for i in range(4):
            src = path/'outbound'/f'live-{i}.json.gz'
            files.add(src)
            controls[role].extend(_read(src)['games'])
    groups = {k:[] for k in ROLES}
    cpu = 0.
    for i in range(4):
        deck = _read(source.SOURCES[i//2](i%2))['deck']
        for key in deck['continuation_ids']:
            deck['shots'][str(key)] = pool.rotate(raw[key])
        for index,role in enumerate(ROLES):
            folder = ROOT/role
            paths = (folder/f'live-{i}.json.gz',folder/f'replay-{i}.json')
            files.update(paths)
            data,check = map(_read,paths)
            for d in (data,check):
                assert d['role']==role and d['online']==(index==0) and d['feeds_sha256']==feeds_digest
                assert all(digest(k)==v for k,v in d['pins'].items())
                cpu += d['cpu']
            with job.context(index*4+i,True):
                replay.reissue(arm,data,deck,ready)
            for g,proof in zip(data['games'],check['proofs'],strict=True):
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                for p,c in zip(g['points'],proof,strict=True):
                    assert w.digest_json(p['events'])==c['events']
                    assert w.digest_json(p['placements'])==c['placements']
                    assert p['closing_count']==c['count']['closing']
                assert g['returns']==g['points'][-1]['closing_count']
                groups[role].append(g)
    assert len({g['points'][0]['card']['id'] for g in groups['online']}-seen)==16
    comparisons = {k:compare(groups['online'],v,k=='frozen')
                   for k,v in dict(**controls,frozen=groups['frozen']).items()}
    stats = {}
    for k,games in dict(**controls,**groups).items():
        s = stats[k] = prior.score.summary(games)
        s.pop('passes')
        s['misses'] = sum(p['reason']=='opponent_miss' for g in games for p in g['points'])
        s['groups'] = [sum(s['scores'][i:i+8]) for i in (0,8)]
        s['without_offer'] = sum(p['reason']=='no_playable_feed' for g in games for p in g['points'])
    a,b = comparisons['outbound'],comparisons['frozen']
    keep = (a['delta']>=4 and a['without_best']>0 and min(a['groups'])>=0 and
            stats['online']['zeros']<=stats['outbound']['zeros'])
    gain = (b['without_best']>0 and min(b['groups'])>0 and stats['online']['zeros']<=stats['frozen']['zeros'])
    return dict(keep=keep,gain=gain,stats=stats,comparisons=comparisons,cpu=cpu,
            hold=_read(source.ROOT/'results.json')['sets'][-1]['hold']['total'],
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['keep'],d['gain'])
    for k,v in d['stats'].items():
        print(k,v['groups'],v['total'],v['zeros'],v['median'],v['scores'],v['misses'])
    for k,v in d['comparisons'].items():
        print(k,{key:val for key,val in v.items() if key!='rows'})
