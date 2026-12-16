"""CL328. Post-hoc diagnosis of earliest changes on matched games."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import active_switch_trials as trial
from .active_switch_trials import ROOT,_read,_write,digest


def first_change(a,b):
    step = 0
    for j,(p,q) in enumerate(zip(a['points'],b['points'])):
        for t,(x,y) in enumerate(zip(p['actions'],q['actions'])):
            if x!=y:
                assert p['obs'][t]==q['obs'][t]
                return dict(step=step+t,point=j,tick=t,delta=float(np.linalg.norm(np.subtract(x,y))),
                            leg=sum(r['tick']<=step+t for r in a['requests']))
        assert p['actions']==q['actions'] and p['events']==q['events']
        step += len(p['actions'])
    assert len(a['points'])==len(b['points']) and a['returns']==b['returns']
    return None


def history(g,m,limits):
    policy = trial.actor.memory.evidence.policy
    t = 0
    times = {r['tick']:r for r in g['requests']}
    signals = []
    for p in g['points']:
        for i in range(len(p['obs'])):
            if t+i not in times:
                continue
            req = times[t+i]
            assert req['weight']==m.weight()
            obs = policy.sensor.encoder(np.array([r[2] for r in p['obs'][i:i+13]]))
            u = np.array(p['issued'][i:i+12])
            estimate = m.memory.read()
            refs = policy.reconstruct(np.stack([policy.EYE,estimate]),u,obs[0],limits)
            pred = policy.forecast(m.memory.model,obs,refs,'carry')
            errors = (pred-obs[2:].ravel()).reshape(2,11,5)
            loss = (errors**2).sum(2)
            diff = (loss[0]-loss[1])/(2*.012**2)
            pre = m.total
            m.update(obs,obs[0],u,limits)
            np.testing.assert_allclose(diff.mean(),m.last,atol=1e-10)
            signals.append(dict(pre=pre,six=float(diff[:5].mean()),change=m.last))
        t += len(p['obs'])
    assert len(times)==len(signals)
    return signals


def report():
    files = {Path(__file__),Path(trial.__file__),ROOT/'results.json'}
    rows = []
    games = []
    for slot in range(4):
        path = ROOT/f'live-{slot}.json.gz'
        files.add(path)
        games.append(_read(path)['games'])
    data,_ = trial.job.practice.load(files)
    models = trial.actor.memory.fit(data['q'][:,0],data['ref'])
    limits = trial.game.motor.Motor(False).limits
    for panel in range(2):
        memory = trial.actor.memory.evidence.Evidence(models)
        for i,(a,b) in enumerate(zip(games[panel],games[panel+2],strict=True)):
            m = np.array(a['requests'][0]['transform'])
            true = trial.job.interface(trial.setting(panel,i))
            change = first_change(a,b)
            outcomes = []
            for g in (a,b):
                p = g['points'][-1]
                attempts = [e for e in p['events'] if e['kind']=='contact' and e.get('side')==1]
                outcomes.append(dict(returns=g['returns'],points=len(g['points']),
                      terminal=p['terminal'].get('reason'),contacts=len(attempts),
                      misses=sum(q['reason']=='opponent_miss' for q in g['points']),
                      answered=sum(sum(e['kind']=='legal_return' and e['side']==-1 for e in q['events'])-1
                                   for q in g['points'] if q['offers'])))
            rows.append(dict(panel=panel,index=i,launch=a['points'][0]['card']['id'],
                       signals=history(a,memory,limits),first=change,error=float(np.linalg.norm(m-true)),weight=a['requests'][0]['weight'],
                       online=outcomes[0],frozen=outcomes[1]))
    return dict(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'diagnosis.json',r)
    for panel in (0,1):
        for t in (slice(8),slice(8,12),slice(12,16)):
            rows = [v for v in r['rows'] if v['panel']==panel][t]
            print(panel,np.round([v['error'] for v in rows],2),[v['first']['leg'] if v['first'] else 0 for v in rows])
    for role in ('online','frozen'):
        values = [v[role] for v in r['rows']]
        print(role,Counter(v['terminal'] for v in values),[sum(v[k] for v in values)
                 for k in ('points','misses','answered','returns')])
