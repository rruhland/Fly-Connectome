"""CL413. Complete game reissues and reconstruction of the transferred policy."""
from pathlib import Path
import numpy as np
from . import achieved_games as study,center_panel_score as check
from .achieved_games import ROOT,ROLES,allocation,game,earlier,replay,digest,_read,_write


def load(path,files):
    files.add(path)
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def finish(arm,warm,files):
    d = load(ROOT/'online/live-0.json.gz',files)
    agent = study.Rally(arm,'online',warm)
    assert len(d['games'])==16 and d['practice']==warm.n
    for i,g in enumerate(d['games']):
        agent.begin((-1,1)[i%2])
        for p in g['points']:
            agent.point()
            for (receipt,x,q,ref),u in zip(p['obs'],p['actions'],strict=True):
                cmd = agent.step(receipt,x,np.array(q),np.array(ref))
                np.testing.assert_array_equal(np.r_[cmd,0.],u)
        assert agent.requests==g['requests'] and agent.player.model.n==g['history']
    model = agent.player.model
    model.reset()
    return model


def contrast(a,b):
    assert len(a)==len(b)==16
    gain = np.subtract(a,b)
    return dict(total=int(gain.sum()),halves=gain.reshape(2,-1).sum(axis=1).tolist(),
        saved=[i for i in range(16) if a[i] and not b[i]],lost=[i for i in range(16) if b[i] and not a[i]],
        without_best=int(gain.sum()-max(gain.max(),0)))


def assess(scores):
    def passes(k):
        p = contrast(scores[k],scores['cold'])
        return (np.count_nonzero(scores[k])>=8 and (p['total']>=6 or len(p['saved'])-len(p['lost'])>=3))
    p = contrast(scores['online'],scores['frozen'])
    return dict(acquired=passes('frozen'),continued=passes('online'),
       online=passes('online') and min(p['halves'])>0 and len(p['saved'])>=len(p['lost']))


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    files = {Path(__file__),*(Path(m.__file__) for m in (study,allocation,replay,earlier,check,check.audit,
             check.audit.audit,check.audit.timing,check.earlier))}
    arm = body.Arm()
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    deck = load(allocation.ALLOCATION,files)['deck']
    series,summary = {},{}
    cpu = 0.
    with study.context():
        for i,role in enumerate(ROLES):
            d = load(ROOT/role/f'live-{i}.json.gz',files)
            proof = load(ROOT/role/f'replay-{i}.json',files)
            assert d['role']==role
            cpu += d['cpu']+proof['cpu']+d['training_cpu']+proof['training_cpu']
            earlier.check(arm,d,deck,ready)
            for g,cases in zip(d['games'],proof['proofs'],strict=True):
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                for p,c in zip(g['points'],cases,strict=True):
                    assert w.digest_json(p['events'])==c['events']
                    assert w.digest_json(p['placements'])==c['placements']
                    assert c['count']['closing']==p['closing_count']
                assert g['returns']==g['points'][-1]['closing_count']
            series[role] = d['games']
            v = check.statistics(d['games'])
            v['blocks'] = [sum(v['scores'][j:j+4]) for j in range(0,16,4)]
            ts = []
            for g in d['games']:
                times = [e[1] for p in g['points'] for e in p['times']]
                for r in g['requests']:
                    i = r['tick']
                    ts.extend(times[i:min(i+46,i+int(np.ceil(r['clock']+2)),r.get('recovery',i+46))])
            v['active'] = check.audit.timing.latency(np.array(ts))
            summary[role] = v
    warm,ids,_ = study.train(files)
    post = finish(arm,warm,files)
    assert ids.isdisjoint(map(int,deck['fingerprints']))
    diff = check.earlier.first(series['online'][0],series['frozen'][0])
    scores = {k:v['scores'] for k,v in summary.items()}
    return dict(stats=summary,cpu=cpu,first_difference=diff,training=warm.n,post=post.n,
        deltas={a+'_'+b:contrast(scores[a],scores[b]) for a in ROLES[:2] for b in ROLES if a!=b},
        decision=assess(scores),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,r in d['stats'].items():
        print(k,r['scores'],r['total'],r['median'],r['first'],r['later'],r['active'])
    print(d['decision'],d['deltas'],d['first_difference'],d['cpu'])
