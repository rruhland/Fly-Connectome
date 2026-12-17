"""CL409. Check live responses from the same batch readout as CL408."""
from pathlib import Path
import numpy as np
from . import live_timing as live,live_velocity_score as audit
from .live_timing import ROOT,ROLES,SETTINGS,earlier,allocation,game,agent,practice,digest,_read,_write
from .live_velocity_score import check,bands


def pair(a,b):
    def compare(ids):
        delta = [a[i]-b[i] for i in ids]
        return dict(delta=sum(delta),without_best=sum(delta)-max(0,max(delta)),
            longer=sum(z>0 for z in delta),shorter=sum(z<0 for z in delta),
            saved=[i for i in ids if a[i] and not b[i]],lost=[i for i in ids if b[i] and not a[i]])
    return dict(all=compare(range(16)),changed=compare([i for i in range(16) if i//4!=2]),
           joint=compare([i for i in range(16) if i//4 in (1,3)]))


def assess(pairs):
    def gain(name):
        v = pairs[name]['changed']
        return v['delta']>=3 and v['without_best']>0
    def accepts(k):
        v = pairs[k+'_visual']['all']
        return gain(k+'_visual') and gain(k+'_simple') and len(v['lost'])<=len(v['saved'])+1
    return dict(current=accepts('current'),carry=accepts('carry') and gain('carry_current'))


def verify(games,role,coef,train,bank):
    history = None
    timing,notes = [],[]
    for i,g in enumerate(games):
        gain,lag,vel = SETTINGS[i//4]
        stream,commands,times = [],[],[]
        for p in g['points']:
            assert p['gain']==gain and len(p['issued'])==len(p['actions'])
            sent = np.array(p['issued'])
            assert np.max(abs(sent))<=.8
            np.testing.assert_array_equal(live.timing.deliver(sent[None],lag)[0],np.array(p['actions'])[:,:5])
            stream.extend(p['obs'])
            commands.extend(p['issued'])
            times.extend([x[1] for x in p['times']])
        assert len(g['requests'])==g['returns']+1
        for j,r in enumerate(g['requests']):
            t = r['tick']
            packets = [None if v[1] is None else np.array(v[1])*[1.,1.,1.,vel,vel,vel] for v in stream[t:t+11]]
            readings = agent.sensor.encoder(np.array([v[2] for v in stream[t:t+7]]))
            predictions,weights = agent.read(bank.observer,train,packets,r['sign'],True)
            np.testing.assert_array_equal(r['correction'],weights)
            prefix = np.array(commands[t:t+6])
            raw = agent.issue(predictions,0.)
            np.testing.assert_array_equal(prefix,raw[:6])
            z,simple = agent.evidence(coef,bank.limits,readings,prefix)
            lead = dict(carry=agent.estimate(history,z),current=z,simple=simple,visual=0.)[role]
            if role=='carry':
                history = lead
            assert r['body']==dict(lead=lead,estimate=z,simple=simple)
            n = min(46,len(commands)-t,r.get('recovery',t+46)-t)
            assert n>=11
            expected = agent.issue(predictions,lead)
            np.testing.assert_array_equal(expected[:n],commands[t:t+n])
            timing.extend(times[t:t+11])
            notes.append(dict(i=i,j=j,lead=lead,changed=int(np.any(expected[:n]!=raw[:n],axis=1).sum())))
    return dict(entries=notes,latency=check.audit.timing.latency(np.array(timing)))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (live,audit,allocation,live.replay,earlier,bands,bands.plane,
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
    coef,train = practice.training(files)
    bank = game.game.motor.Motor(False)
    scores,updates = {},{}
    cpu = 0.
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz')
        proof = load(ROOT/role/f'replay-{i}.json')
        assert d['role']==role
        cpu += d['cpu']+proof['cpu']
        with live.context():
            earlier.check(arm,d,deck,ready)
        for g,cases in zip(d['games'],proof['proofs'],strict=True):
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
        updates[role] = verify(d['games'],role,coef,train,bank)
        v = check.statistics(d['games'])
        v['blocks'] = [sum(v['scores'][j:j+4]) for j in range(0,16,4)]
        v['bands'] = bands.summarize([r for g in d['games'] for r in bands.records(g)])
        scores[role] = v
    comparisons = {a+'_'+b:pair(scores[a]['scores'],scores[b]['scores']) for a,b in
          [('carry','visual'),('current','visual'),('simple','visual'),('carry','current'),('carry','simple'),('current','simple')]}
    return dict(stats=scores,updates=updates,cpu=cpu,pairs=comparisons,decision=assess(comparisons),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['decision'])
    for k,g in d['stats'].items():
        print(k,*(g[j] for j in ('total','median','zeros','max','blocks','first','later','scores','opponent_misses')))
        print(d['updates'][k]['latency'])
    for k,g in d['pairs'].items():
        print(k,g['changed'])
