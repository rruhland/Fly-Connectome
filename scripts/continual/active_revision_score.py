"""CL400. Strict prequential checks and physiological motion consequences."""
from pathlib import Path
import numpy as np
from . import active_revision_trials as run,optical_servo_score as timing,intent_transfer as prior
from .active_revision_trials import ROOT,agent,job,cuts,ROLES,_read,_write,digest


def stats(rows):
    def count(k):
        saved,lost = [],[]
        a = []
        for r in rows:
            b = r['outcomes'][0]
            v = r['outcomes'][ROLES.index(k)]
            a.append(v)
            if bool(v['side'])!=bool(b['side']):
                (saved if v['side'] else lost).append([r['id'],r['leg']])
        return dict(n=len(a),legal=sum(bool(v['side']) for v in a),stable=sum(v['stable'] for v in a),
             hit=sum(v['hit'] for v in a),saved=saved,lost=lost)
    return {k:count(k) for k in ROLES}


def errors(rows):
    valid = [r['measurement']['values'] for r in rows if r['measurement']['label'] is not None]
    def calc(k):
        delta = np.array([np.subtract(v[k],v['later']) for v in valid])
        return dict(rms=float(np.mean((delta/agent.SCALE)**2)**.5),
            position=float(np.mean(np.linalg.norm(delta[:,:2],axis=1))),time=float(np.mean(abs(delta[:,2]))))
    return dict(n=len(valid),**{k:calc(k) for k in ('keep','half','replace','learn','last','omit')})


def assess(groups,rescues):
    def improves(g):
        v = g['later']
        return (v['learn']['legal']>=v['keep']['legal']+2 and v['learn']['stable']>v['keep']['stable']
                and all(v['learn']['legal']>v[k]['legal'] for k in ('anchor','last'))
                and len(g['opening']['learn']['lost'])<=1)
    def total(k):
        return sum(g['later'][k]['legal'] for g in groups)
    return dict(passed=all(map(improves,groups)) and total('learn')>max(total('replace'),total('half')),
                common=len(rescues)>=2)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    player,shift = job.motor.Motor(False),job.load_shift()
    reference = prior.ROOT/'0/results.json'
    files = {Path(__file__),Path(run.__file__),Path(timing.__file__),reference}
    cohort = {r['id'] for r in _read(reference)['ceiling']['earlier']['rows'] if not any(r['legal'])}
    assert len(cohort)==7
    groups,times = [],[]
    cpu = branches = 0
    for panel in (0,1):
        schedule = run.schedule(panel,player,files)
        lookup = {}
        for slot in (2*panel,2*panel+1):
            path = ROOT/f'case-{slot}.json.gz'
            files.add(path)
            data = _read(path)
            assert all(digest(k)==v for k,v in data['pins'].items())
            cpu += data['cpu']
            for r,(_,p,t,j,req,h) in zip(data['rows'],cuts.cases(slot,files),strict=True):
                key = r['id'],r['leg']
                assert key==(p['card']['id'],j) and key not in lookup
                meta = r['measurement']
                current = schedule[key]
                assert all(v==meta[k] for k,v in current.items() if k!='ns')
                actions = run.generate(player,arm,shift,h,req,current)
                np.testing.assert_array_equal(r['u'],actions)
                n = meta['t']
                np.testing.assert_array_equal(actions[:,:n],np.tile(actions[0,:n],(len(ROLES),1,1)))
                job.check(p,j,r['outcomes'][0])
                assert not any(v['hit'] and v['tick']<=n for v in r['outcomes'])
                times.append(meta['ns']+meta['policy'])
                lookup[key] = r
                branches += r['branches']
        rows = [lookup[k] for k in schedule]
        assert len(rows)==(81,70)[panel]
        earlier = []
        for r in rows:
            m = r['measurement']
            assert len(earlier)==m['n']
            z = m['values']
            diff = (np.array(z['replace'])-z['keep'])/agent.SCALE
            for role,history in [('learn',earlier),('last',earlier[-1:]),('omit',earlier[:-1])]:
                if history:
                    x,y = map(np.stack,zip(*history))
                    w = np.linalg.solve(np.eye(6)+x.T@x,x.T@y)
                    pred = np.clip(diff@w,-2.,2.)*agent.SCALE+z['keep']
                else:
                    pred = z['keep']
                np.testing.assert_allclose(pred,z[role],rtol=0.,atol=1.e-10)
            if m['label'] is not None:
                earlier.append((diff,(np.array(z['later'])-z['keep'])/agent.SCALE))
        groups.append(dict(opening=stats([r for r in rows if not r['leg']]),
            later=stats([r for r in rows if r['leg']]),errors=errors(rows),
            lead=float(np.median([r['clock']-r['measurement']['t'] for r in rows]))))
    common = [lookup[i,1] for i in sorted(cohort)]
    rescues = [r['id'] for r in common if any(v['stable'] for v in r['outcomes'])]
    return dict(cpu=cpu,groups=groups,branches=branches,common=stats(common),rescues=rescues,
        decision=assess(groups,rescues),latency=timing.latency(times),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(ROLES)
    for g in d['groups']:
        for k in ('opening','later'):
            print(k,[(v['legal'],v['stable'],len(v['saved']),len(v['lost'])) for v in g[k].values()])
        print(g['lead'],g['errors']['n'],[(k,round(g['errors'][k]['rms'],3)) for k in ('keep','half','replace','learn')])
    print('common',[(v['hit'],v['legal'],v['stable']) for v in d['common'].values()])
    print(d['decision'],d['rescues'],d['cpu'],d['branches'],d['latency'])
