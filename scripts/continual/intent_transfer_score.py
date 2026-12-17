"""CL399. Match first earned opportunities and separate warming from new writes."""
from pathlib import Path
import sys
import numpy as np
from . import intent_transfer as job,early_intent_score as old
from .early_intent_score import bands,check
from .intent_transfer import ROOT,ROLES,prior,game,digest,_read,_write


def compare(a,b):
    earlier = check.contrast(a,b,False)
    gains = [r['delta'] for r in earlier['rows']]
    second = dict(saved=[],lost=[],matched=0,unmatched=[])
    for u,v in zip(a,b,strict=True):
        assert bool(u['returns'])==bool(v['returns'])
        if u['returns']:
            s,t = [list(bands.records(g))[1] for g in (u,v)]
            key = s['start']
            if s['projection']!=t['projection']:
                second['unmatched'].append(key)
                continue
            second['matched'] += 1
            if s['legal']!=t['legal']:
                second['saved' if s['legal'] else 'lost'].append(key)
    earlier.pop('passed')
    second['net'] = len(second['saved'])-len(second['lost'])
    return dict(earlier,halves=[sum(gains[:8]),sum(gains[8:])],second=second)


def assess(pairs):
    def helps(k):
        p = pairs[k]
        return p['delta']>=3 and p['second']['net']>=0
    transfer = helps('fixed_wait')
    online = all(helps(k) and pairs[k]['without_best']>=0 for k in ('continue_fixed','continue_reset'))
    overall = helps('continue_wait') and pairs['continue_wait']['second']['net']>=1
    return dict(transfer=transfer,online=online,overall=overall,advance=online or transfer or overall)


def audit_updates(role,games):
    earlier = [r['lesson'] for g in _read(job.WARM)['games'][:2] for r in g['requests'] if 'lesson' in r]
    memory = [] if role=='wait' else earlier.copy()
    active,leads,sizes = [],[],[]
    for g in games:
        if role=='reset':
            memory = earlier.copy()
        sizes.append(len(memory))
        for j,r in enumerate(g['requests']):
            if 'lesson' not in r:
                continue
            v = r['lesson']
            assert v['n']==len(memory) and v['tick']<r['tick']
            assert v['active']==bool(j and role!='wait')
            if memory:
                x = np.array([z['x'] for z in memory])
                y = np.array([z['target'] for z in memory])
                w = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
                np.testing.assert_allclose(np.clip(v['x']@w,-.8,.8),v['prediction'][0],atol=1.e-10,rtol=0.)
            else:
                assert not np.any(v['prediction'])
            if v['active']:
                active.append(v)
                leads.append(r['tick']-v['tick'])
            if role!='fixed':
                memory.append(v)
    return dict(before=sizes,after=len(memory),lead=leads,error=prior.errors(active) if active else None)


def measure(games):
    d = check.statistics(games)
    d['blocks'] = [sum(d['scores'][i:i+4]) for i in range(0,16,4)]
    low = [r for g in games for r in bands.records(g) if r['number']>1 and r['band'] in ('low','both')]
    d['low'] = [len(low),sum(r['contact'] for r in low),sum(r['legal'] for r in low)]
    return d


def common_second(series):
    # Exploratory ceiling conditional on the first legal return only.
    # Never use total game score as a reward for unchosen movements.
    result = []
    for games in zip(*series.values(),strict=True):
        if not games[0]['returns']:
            assert all(not g['returns'] for g in games)
            continue
        rows = [list(bands.records(g))[1] for g in games]
        if not all(r['projection']==rows[0]['projection'] for r in rows):
            continue
        assert all(r['start']==rows[0]['start'] for r in rows)
        result.append(dict(id=rows[0]['start'],legal=[r['legal'] for r in rows],band=rows[0]['band'],
            contact=[r['contact'] for r in rows],reason=[r['reason'] for r in rows]))
    return dict(n=len(result),any=sum(any(r['legal']) for r in result),
                all=sum(all(r['legal']) for r in result),roles=list(series),rows=result)


def report(panel):
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    folder = ROOT/str(panel)
    files = {Path(__file__),Path(job.__file__),Path(old.__file__),Path(bands.__file__),Path(bands.plane.__file__),
             Path(check.__file__),Path(check.earlier.__file__),Path(check.audit.__file__),Path(check.audit.timing.__file__),
             Path(check.audit.audit.__file__),job.WARM}
    if panel:
        files.add(ROOT/'0/results.json')
        assert _read(ROOT/'0/results.json')['decision']['advance']
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = job.deck_for(panel,files)
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    series,updates = {},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        d = load(folder/role/f'live-{i}.json.gz')
        proof = load(folder/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        job.check(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
        updates[role] = audit_updates(role,d['games'])
    for role in ROLES[:3]:
        for g,h in zip(series[role],series['wait'],strict=True):
            old.verify_opening(g,h)
    assert check.earlier.first(series['continue'][0],series['reset'][0]) is None
    stats = {k:measure(v) for k,v in series.items()}
    pairs = {a+'_'+b:compare(series[a],series[b]) for a,b in
             [('fixed','wait'),('continue','fixed'),('continue','reset'),('continue','wait')]}
    earlier = {}
    for i,k in enumerate(prior.ROLES):
        earlier[k] = load(prior.ROOT/k/f'live-{i}.json.gz')['games']
    earlier['wait'] = load(prior.FROZEN)['games']
    ceiling = dict(current=common_second(series),earlier=common_second(earlier))
    return dict(cpu=cpu,stats=stats,pairs=pairs,updates=updates,decision=assess(pairs),ceiling=ceiling,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    panel = int(sys.argv[1])
    d = report(panel)
    _write(ROOT/str(panel)/'results.json',d)
    print(d['decision'],d['cpu'])
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later','low','opponent_misses')))
    for k,g in d['pairs'].items():
        print(k,*(g[j] for j in ('delta','halves','without_best','second','lengthened','shortened')))
    for k in ('policy','loop'):
        print(k,d['stats']['continue'][k])
