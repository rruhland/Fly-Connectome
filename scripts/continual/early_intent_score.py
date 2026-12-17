"""CL398. Check trajectory ordering, motor labels, openings and independent replay."""
from pathlib import Path
import numpy as np
from . import rally_losses as bands
from . import early_intent_trials as job,center_panel_score as check
from .early_intent_trials import learn,ROOT,ROLES,game,replay,digest,_read,_write


def lessons(games):
    fs,ys = [],[]
    groups = [[],[]]
    delays = []
    for i,g in enumerate(games):
        for j,r in enumerate(g['requests']):
            if 'lesson' not in r:
                continue
            v = r['lesson']
            assert v['n']==len(fs) and v['tick']<r['tick']
            assert v['active']==bool(j)
            f,y = np.array(v['x']),np.array(v['target'])
            # Replay each prediction by a full batch refit on strict predecessors.
            if fs:
                x = np.stack(fs)
                t = np.stack(ys)
                w = np.linalg.solve(x.T@x+np.eye(8),x.T@t)
                expected = np.stack([f@w,t.sum(0)/(1+len(t)),t[-1]])
                np.testing.assert_allclose(np.clip(expected,-.8,.8),v['prediction'],atol=1.e-10,rtol=0.)
            else:
                assert not np.any(v['prediction'])
            fs.append(f)
            ys.append(y)
            if j:
                groups[i//12].append(v)
                delays.append(r['tick']-v['tick'])
    return dict(n=len(fs),lead=delays,early=[dict(n=len(a),error=learn.errors(a) if a else None) for a in groups])


def verify_opening(g,h):
    # The first decision that differs must be a logged preparatory command
    # following an arm return. Opening faults must be identical.
    change = check.earlier.first(g,h)
    assert check.audit.breakdown(g)[0]['legal']==check.audit.breakdown(h)[0]['legal']
    if change is not None:
        j,t = change
        assert h['returns'] and g['returns']
        prefix = g['points'][j]['obs'][:t+1]
        receipts = [i for i,o in enumerate(prefix) if o[0]]
        assert len(receipts)>=1+int(j==0)
        # At the first eligible packet the preparatory command can change,
        # including if the ordinary later cue never arrives.
        active = prefix[receipts[-1]:]
        assert any(learn.features(x,1) is not None for _,x,_,_ in active)
        assert not any(game.game.credit_cue.eligible('credit',x,True) and
                       x[1]>game.game.motor.cam.PLANE for _,x,_,_ in active)


def assess(stats,pairs):
    v = pairs['wait']
    def ratio(k):
        later = stats[k]['later']
        return later[2]/max(1,later[0])
    return bool(min(v['halves'])>0 and v['without_best']>0 and stats['learn']['median']>=2 and
        all(pairs[k]['delta']>0 for k in ('mean','last')) and ratio('learn')>ratio('wait'))


def diagnostic(series):
    # Only the second opportunity has an earned incoming ball in common
    # across roles. Check separation before comparing legal outcomes.
    first = {}
    totals = {}
    for role,games in series.items():
        records = [r for g in games for r in bands.records(g) if r['number']>1]
        first[role] = {r['start']:r for r in records if r['number']==2}
        def count(a):
            return [len(a),sum(v['contact'] for v in a),sum(v['legal'] for v in a)]
        totals[role] = dict(second=count(list(first[role].values())),
            low=count([r for r in records if r['band'] in ('low','both')]),
            subsequent=count([r for r in records if r['number']>2]))
    pairs = {}
    for k in ('wait','mean','last'):
        a,b = first['learn'],first[k]
        assert a.keys()==b.keys()
        matches = [i for i in a if a[i]['projection']==b[i]['projection']]
        pairs[k] = dict(matched=len(matches),
            gained=[i for i in matches if a[i]['legal'] and not b[i]['legal']],
            lost=[i for i in matches if b[i]['legal'] and not a[i]['legal']])
    return dict(by_role=totals,second_pairs=pairs)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(bands.__file__),Path(bands.plane.__file__),Path(__file__),Path(job.__file__),Path(learn.__file__),Path(replay.__file__),Path(check.__file__),
             Path(check.earlier.__file__),Path(check.audit.__file__),Path(check.audit.timing.__file__),
             Path(check.audit.audit.__file__),ROOT/'screen.json',learn.FROZEN}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    game.allocation.check(deck,files)
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    assert load(ROOT/'screen.json')==learn.screen()
    series = dict(wait=load(learn.FROZEN)['games'])
    cpu = 0.
    updates = {}
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz')
        proof = load(ROOT/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        with job.context():
            replay.check(arm,d,deck,ready)
        for g,cases,h in zip(d['games'],proof['proofs'],series['wait'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
            verify_opening(g,h)
        series[role] = d['games']
        updates[role] = lessons(series[role])
    stats = {k:check.statistics(v) for k,v in series.items()}
    pairs = {k:check.contrast(series['learn'],v,False) for k,v in series.items() if k!='learn'}
    return dict(diagnostic=diagnostic(series),cpu=cpu,stats=stats,pairs=pairs,updates=updates,passed=assess(stats,pairs),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['passed'],d['cpu'])
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later','opponent_misses')))
    for k,g in d['pairs'].items():
        print(k,*(g[j] for j in ('delta','halves','without_best','saved','displaced','lengthened','shortened')))
    for k in ('updates','policy','loop'):
        print(k,d[k]['learn'] if k=='updates' else d['stats']['learn'][k])
