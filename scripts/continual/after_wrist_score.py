"""CL415. Verify the eight switches into active table games."""
from pathlib import Path
from copy import deepcopy
import numpy as np
from . import after_wrist as study,drive_observer as sensor
from .after_wrist import ROOT,ROLES,game,replay,digest,_write
from .achieved_games import _read
from .achieved_score import check,load


def paired(a,b):
    assert len(a)==len(b)==24
    delta = np.subtract(a,b).reshape(8,3)
    opening = np.subtract(np.sign(a),np.sign(b)).reshape(8,3)
    first = int(opening[:,0].sum())
    return dict(total=int(delta.sum()),forks=delta.sum(axis=1).tolist(),first=int(delta[:,0].sum()),
        later=int(delta[:,1:].sum()),first_opening_change=first,opening_change=int(opening.sum()),
        saves=[i for i,v in enumerate(opening.ravel()) if v>0],lost=[i for i,v in enumerate(opening.ravel()) if v<0],
        interference=bool(delta.sum() < -2 or opening.sum() < -1 or first<=-2))


def matched(arm,files,games):
    # Descriptive diagnostic on identical public prefixes of the omit player.
    # Each new fork begins with one wrist history or none. Use the recorded
    # reference and action to update all counterfactual models on each tick.
    omit,_ = study.forks(files,False)
    updated,_ = study.forks(files,True)
    records = []
    for i,g in enumerate(games[::3]):
        p = g['points'][0]
        r = g['requests'][0]
        t = r['tick']
        _,x,q,ref = p['obs'][t]
        player = study.table.study.Player(arm,'online',omit[i])
        player.cue(dict(x=x,q=np.array(q),ref=np.array(ref)),r['sign'])
        assert player.clock==r['clock']
        models = [player.model,*deepcopy(updated)]
        commands = []
        end = min(len(p['obs']),t+46,t+int(np.ceil(player.clock+2)),r.get('recovery',t+46))
        for j in range(t,end):
            _,_,q,ref = p['obs'][j]
            rates = []
            for m in models:
                m.observe(q,ref,True)
                rates.append(m.read(player.goal,player.speed,player.clock-(j-t)))
                m.record(p['actions'][j])
            np.testing.assert_array_equal(rates[0],p['actions'][j][:5])
            commands.append(rates)
        u = np.stack(commands)
        v = u[:,1+i]
        delta = v-u[:,0]
        assert len(v)>0
        records.append(dict(seed=31941400+i,ticks=len(v),max_rate=float(abs(delta).max()),
            max_reference=float(abs(np.cumsum(delta,axis=0)*player.model.stride).max()),
            rms=float(np.sqrt(np.mean(delta**2))),
            other_rms=float(np.sqrt(np.mean((v[:,None]-np.delete(u,[0,1+i],axis=1))**2)))))
    return records


def physical(a,b):
    left,right = a['points'][0],b['points'][0]
    t = a['requests'][0]['tick']
    assert t==b['requests'][0]['tick'] and left['obs'][:t+1]==right['obs'][:t+1]
    hit = [p['placements']['delivered'][0]['near_contact'] for p in (left,right)]
    end = min([t+32]+[v['step'] for v in hit if v])
    (q,r),(other,ref) = [np.array([v[2:] for v in p['obs'][t:end]]).transpose(1,0,2) for p in (left,right)]
    assert len(q)==end-t
    return dict(ticks=len(q),angle=float(abs(q-other).max()),reference=float(abs(r-ref).max()),
        rounded_changed=int((sensor.encoder(q)!=sensor.encoder(other)).sum()),readings=q.size)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (study,sensor,replay,check,check.earlier,check.audit,
             check.audit.audit,check.audit.timing))}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = game.deck_for(files)
    cpu = 0.
    series,stats = {},{}
    for i,role in enumerate(ROLES):
        d = load(ROOT/role/f'live-{i}.json.gz',files)
        proof = load(ROOT/role/f'replay-{i}.json',files)
        assert d['role']==role and d['starting']==proof['starting']
        cpu += sum(x['cpu']+x['restore_cpu'] for x in (d,proof))
        with study.context(i):
            replay.check(arm,d,deck,ready)
        ts = []
        n = 0
        for j,(g,cases) in enumerate(zip(d['games'],proof['proofs'],strict=True)):
            if j%3==0:
                n = d['starting'][j//3]
            assert g['history']>n
            n = g['history']
            assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
            for p,c in zip(g['points'],cases,strict=True):
                assert w.digest_json(p['events'])==c['events']
                assert w.digest_json(p['placements'])==c['placements']
                assert c['count']['closing']==p['closing_count']
            assert g['returns']==g['points'][-1]['closing_count']
            times = [v[1] for p in g['points'] for v in p['times']]
            for r in g['requests']:
                t = r['tick']
                ts.extend(times[t:min(t+46,t+int(np.ceil(r['clock']+2)),r.get('recovery',t+46))])
        series[role] = d['games']
        stats[role] = dict(check.statistics(d['games']),active=check.audit.timing.latency(np.array(ts)),
                           starting=d['starting'])
    diffs = [check.earlier.first(a,b) for a,b in zip(series['carry'],series['omit'],strict=True)]
    v = paired(stats['carry']['scores'],stats['omit']['scores'])
    motion = matched(arm,files,series['omit'])
    observed = [physical(a,b) for a,b in zip(series['carry'],series['omit'],strict=True)]
    return dict(cpu=cpu,stats=stats,paired=v,differences=diffs,motion=motion,observed=observed,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['stats'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['max'],v['active'])
    print(d['paired'],d['differences'],d['cpu'])
