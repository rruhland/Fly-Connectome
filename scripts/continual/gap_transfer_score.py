"""CL1652. Rebuild each adaptive history and grade comparisons on a common clock."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import gap_transfer as experiment, measured_gap_score as prior
from .gap_transfer import ROOT, job, fit, MODES, OBSERVER, OFFERS, path, gap, sim
from .measured_gap_score import audit, stop, validate, motor, repeat, read


def masks(rows,logs,g):
    assert [r['offer'] for r in rows]==list(OFFERS)
    count = 0
    for r,log in zip(rows,logs,strict=True):
        j = r['offer']
        assert r['seed']==experiment.FIRST+9*g+j
        assert r['level']==experiment.level(g,j)
        assert r['release_z']==experiment.HEIGHTS[g][j]*.001
        events = [x for x in r['detections'] if x['gate']['stamp']>=.200][:3]
        for k,(d,t) in enumerate(zip(events,log,strict=True)):
            assert t['remove']==(k in sim.MISSING[experiment.style(g,j)])
            assert t['stamp']==d['gate']['stamp'] and t['read']==d['gate']['read']
            assert d['ball']==(None if t['remove'] else t['mark'])
            count += int(t['remove'] and t['mark'] is not None)
    return count


def certify(rows,g,mode,rec):
    assert fit.src.pins(list(map(Path,rec['pins'])))==rec['pins']
    count = masks(rows,rec['log'],g)
    for r,p in zip(rows,rec['receipts'],strict=True):
        stop.timing.verify(r,p,experiment.clock(g))
    events = [validate(r,mode!='base') for r in rows]
    session = job.law.Session
    changes = []
    class Response(session):
        def read(self,encoder):
            before = self.profile.updates
            result = super().read(encoder)
            changes.append(self.profile.updates-before)
            return result
    with patch.object(job.law,'Session',lambda _:Response(OBSERVER[mode])):
        proof = motor.verify(rows,'base')
    proof['last_profile_updates'] = proof.pop('updates')
    proof['session_updates'] = sum(changes)
    proof.update(removed=count,measured=sum(map(len,events)),
                 reissued=repeat.replay(rows,g,mode,experiment.condition),
                 actuator=audit.receipts(rows,experiment.alternate(g)))
    return proof,events


def difference(x,y,first):
    if first:
        assert all(x[k]==y[k] for k in ('warm','idle','prefix','cue','local_body'))
    for a,b in zip(x['trace'],y['trace'],strict=True):
        if first:
            assert a['obs']==b['obs'] and a['encoder']==b['encoder'] and a['measured']==b['measured']
        if a['issued']!=b['issued']:
            return a['i']
    return None


def grade(r,common,settling):
    # A passive impact during the held tail can pass the lift and rise checks.
    # Preserve the raw count for inspection but award only pre-expiry impacts.
    deadline = next((t['obs']['now'] for t in r['trace'] if t['stopped']),float('inf'))
    eligible = [h for h in r['contacts'] if h['time']<deadline]
    all_impacts = stop.old.grade(r)
    result = prior.prior.measure(dict(r,contacts=eligible),'base',common,settling)
    assert result['hits']==all_impacts['hits']-all_impacts['post_expiry']
    return dict(result,raw_contacts=len(r['contacts']),excluded_hits=all_impacts['post_expiry'])


def compare(batch,events,g):
    ends = {k:stop.settle(rows,experiment.alternate(g)) for k,rows in batch.items()}
    checks = []
    for i,r in enumerate(batch['base']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=experiment.style(g,r['offer']),events={k:v[i] for k,v in events.items()})
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            if not i:
                assert all(a[n]==r[n] for n in ('warm','idle','prefix','cue','local_body'))
                for x,y in zip(a['trace'],r['trace'],strict=True):
                    assert x['obs']['allowed']==y['obs']['allowed']
                    assert x['measured']==y['measured']
                    if x['obs']!=y['obs']:
                        assert events[k][i] and events[k][i][0]['i']==x['i']
                        break
                    if x['issued']!=y['issued']:
                        break
            m = grade(a,common,ends[k][i])
            full = audit.interval(a)
            m.update(full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None))
            if k in ('fixed','reset'):
                m['diff'] = difference(arms['carry'],a,i==0)
                if k=='reset' and not i:
                    assert m['diff'] is None
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        checks.append(item)
    return checks


def block(g):
    files = [Path(m.__file__) for m in
             (experiment,gap,prior,motor,prior.prior,repeat,stop,audit,job.law,stop.batch)]
    files.append(Path(__file__))
    batch,events,proof = {},{},{}
    cost = 0.
    for mode in MODES:
        f = ROOT/f'cost-{mode}-{g}.json'
        files.extend((f,path(g,mode)))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        batch[mode] = rows = read(path(g,mode))
        proof[mode],events[mode] = certify(rows,g,mode,rec)
    checks = compare(batch,events,g)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+job.base.cpu(),pins=fit.src.pins(files)),
                  f,allow_nan=False)
        f.write('\n')


def contrast(rows,key,other):
    d = [r[key]['hits']-r[other]['hits'] for r in rows]
    by = [sum(v for r,v in zip(rows,d) if r['group']==g) for g in range(4)]
    return dict(net=sum(d),gained=sum(max(0,v) for v in d),lost=sum(max(0,-v) for v in d),
                by_room=by,omit=[sum(d)-v for v in by],
                difference=[(r['seed'],v) for r,v in zip(rows,d) if v])


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:prior.summary(rows,k) for k in MODES}
    for k,s in stats.items():
        s['phases'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==i) for i in range(3)]
        s['by_level'] = [sum(r[k]['hits'] for r in rows if r['level']==v) for v in (.62,.78)]
        print(k,s['hits'],s['reached'],s['phases'],s['gains'],s['losses'])
    contrasts = {a+'-'+b:contrast(rows,a,b) for a,b in
                 [('carry','base'),('carry','reset'),('carry','fixed'),('reset','fixed')]}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                  pins=fit.src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
