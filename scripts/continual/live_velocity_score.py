"""CL407. Verify every sensor transformation, feedback update and streak replay."""
from pathlib import Path
import numpy as np
from . import live_velocity as study,center_panel_score as check,rally_losses as bands
from .live_velocity import ROOT,ROLES,SCHEDULE,model,game,replay,earlier,allocation,fit,digest,_read,_write


def pairs(a,b):
    assert len(a)==len(b)==16
    def part(indices):
        delta = [a[i]-b[i] for i in indices]
        return dict(delta=sum(delta),without_best=sum(delta)-max(0,max(delta)),
              saved=[i for i in indices if a[i] and not b[i]],lost=[i for i in indices if b[i] and not a[i]],
              longer=sum(x>0 for x in delta),shorter=sum(x<0 for x in delta))
    return dict(all=part(range(16)),changed=part([i for i in range(16) if SCHEDULE[i//4]!=1.]),
                ordinary=part(range(8,12)),initial=part(range(0,16,4)))


def assess(comparisons):
    def improves(k):
        p = comparisons[k+'_fixed']
        return (p['changed']['delta']>=5 and p['changed']['without_best']>0 and
                len(p['all']['lost'])<=len(p['all']['saved'])+1)
    def gains(k):
        p = comparisons['carry_'+k]['all']
        return p['delta']>=3 and p['without_best']>0
    return dict(within=improves('reset'),carry=improves('carry') and gains('last') and gains('reset'))


def audit(role,games,train,observer):
    prior = model.START
    updates = 0
    durations,rows = [],[]
    for i,g in enumerate(games):
        obs = [v[1] for p in g['points'] for v in p['obs']]
        actions = np.array([u for p in g['points'] for u in p['actions']])
        times = np.array([v[1] for p in g['points'] for v in p['times']])
        change = SCHEDULE[i//4]
        assert len(g['requests'])==g['returns']+1
        for j,r in enumerate(g['requests']):
            start = r['tick']
            packets = []
            for x in obs[start:start+11]:
                if x is not None:
                    x = np.asarray(x)*[1,1,1,change,change,change]
                packets.append(x)
            assert len(packets)==11 and packets[0] is not None
            assert updates==r['history']
            log,prior = model.history(prior,packets)
            if role=='fixed':
                factors = np.ones(1)
            else:
                factors = np.exp(log[:,ROLES.index(role)])
                updates += sum(model.measure(a,b) is not None for a,b in zip(packets,packets[1:]))
            np.testing.assert_allclose(factors,r['correction'],atol=1.e-13,rtol=0.)
            u = model.move(observer,train,packets[0],r['sign'],factors,role!='fixed')
            n = min(46,len(actions)-start,r.get('recovery',start+46)-start)
            assert n>=11
            np.testing.assert_allclose(u[:n],actions[start:start+n,:5],atol=1.e-11,rtol=0.)
            distances = np.abs(1.-change*factors)
            durations.extend(times[start:start+len(factors)].tolist())
            rows.append(dict(i=i,j=j,legal=j<g['returns'],factor=change,error=distances.tolist()))
        assert updates==g['history']
    return dict(rows=rows,updates=updates,read_latency=check.audit.timing.latency(np.array(durations)))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (study,allocation,replay,earlier,bands,bands.plane,
           check,check.audit,check.audit.audit,check.audit.timing,check.earlier))}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    def load(path):
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        return d
    deck = load(allocation.ALLOCATION)['deck']
    allocation.check(deck,files)
    for i in (0,1):
        path = game.roster.source(i)
        files.add(path)
        assert set(_read(path)['deck']['fingerprints'].values()).isdisjoint(deck['fingerprints'].values())
    train = [x[::16] for x in fit.load(files)[1:]]
    observer = game.game.motor.Motor(False).observer
    series,scores,updates = {},{},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz')
        proof = load(ROOT/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        with study.context():
            earlier.check(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        series[role] = d['games']
        updates[role] = audit(role,d['games'],train,observer)
        v = check.statistics(d['games'])
        v['blocks'] = [sum(v['scores'][j:j+4]) for j in range(0,16,4)]
        v['bands'] = bands.summarize([r for g in d['games'] for r in bands.records(g)])
        scores[role] = v
    assert check.earlier.first(series['carry'][0],series['reset'][0]) is None
    comparisons = {a+'_'+b:pairs(scores[a]['scores'],scores[b]['scores']) for a,b in
          [('carry','fixed'),('reset','fixed'),('last','fixed'),('carry','reset'),('carry','last'),('reset','last')]}
    return dict(stats=scores,updates=updates,cpu=cpu,pairs=comparisons,decision=assess(comparisons),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['decision'])
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later','scores','opponent_misses')))
        print(d['updates'][k]['read_latency'])
    for k,g in d['pairs'].items():
        print(k,g['all'],g['changed'])
