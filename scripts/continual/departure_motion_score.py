"""CL1658. Reconstruct each learned pitch request and check all five actuators."""
import json
from pathlib import Path
import sys

import numpy as np

from . import departure_motion as study, departure_play as sim
from . import gap_transfer_score as baseline, rate_feedback_score as carrier
from .gap_transfer_score import stop, audit, repeat, read, job, experiment, validate
from .departure_motion import ROOT, run, src

STEP = audit.STEP
ACTIVE = ('carrier','learned')


def verify(rows,mode):
    if mode=='carrier':
        return carrier.verify(rows,'instant')
    session = job.law.Session(mode if mode in ('fixed','reset') else 'instant')
    base = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    w = np.array(json.loads((ROOT/'fit.json').read_bytes())['w']).reshape(-1,8)
    decisions = changes = 0
    for row in rows:
        o = np.array(row['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        session.begin()
        np.testing.assert_allclose(row['local_body'],session.body,atol=1.e-8,rtol=0)
        revision = None
        track = []
        for t,age in zip(row['trace'],run.ages(row),strict=True):
            now = np.array(t['issued'][1:4])/STEP-o
            if t['started']:
                body = session.read(np.array(t['encoder']))
            c,m,a = t['choice'],t.get('rateReadout'),t.get('departure')
            assert bool(a)==bool(c)==bool(m)==(t['started'] and not t['stopped'])
            if c:
                b,e = t['opening'],t['effect']
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = b['rise']/b['ratio']
                time,ratio = revision or (b['time']+2*speed*(.55-b['ratio'])/study.G,.55)
                h = (time-t['obs']['now']-.5)*30
                limit = 4 if revision and h<=0 else 7
                assert m['limit']==limit==(7 if c['period'] is None else 4)
                raw = run.fit.input_vector(h,speed,body,ratio,o,ratio!=.55)@base
                side = study.lateral(track,t['obs'],b['time']-2*b['rise']/study.G)
                side *= dict(blind=0,reverse=-1).get(mode,1)
                phase,x = study.features(h,ratio,side)
                gap = o+u-np.array(t['encoder'])/STEP
                coeff = phase@w
                extra = (coeff[:5]@x+coeff[5]*np.clip((np.array(body)-.45)/.32,-1.5,1.5)
                         +coeff[6]*np.clip(gap/16,-2,2)+coeff[7]*np.arange(-1.,2.))
                np.testing.assert_allclose([*raw,h,speed,ratio,*body,*extra,*gap,*side],
                   [*m['raw'],m['h'],m['speed'],m['ratio'],*m['body'],*a['extra'],*a['gap'],*a['side']],
                   atol=1.e-8,rtol=0)
                d = np.clip(np.floor(raw+extra+.32*v-.10*u+.5),np.maximum(-8,v-limit),np.minimum(8,v+limit))
                np.testing.assert_array_equal(d,a['d'])
                np.testing.assert_array_equal(t['braking']['raw'],(u+d)*STEP)
                d = job.law.safe(d,u,o)
                assert abs(t['visionBound']['age']-age)<1.e-8
                np.testing.assert_array_equal(t['visionBound']['raw'],(u+d)*STEP)
                if age>.120-1/30:
                    changes += int(abs(d).max()>4)
                    d = np.clip(d,-4,4)
                np.testing.assert_array_equal(u+d,now)
                assert abs(d-v).max()<=limit
                decisions += 1
            else:
                np.testing.assert_array_equal(now,u)
            if t['started']:
                session.accept((now-u)*STEP)
            v,u = now-u,now
    return dict(decisions=decisions,changes=changes,updates=session.profile.updates)


def block(g):
    files = [Path(m.__file__) for m in (study,sim,baseline,carrier,repeat,stop,audit,job.law,run)]
    files += [Path(__file__),experiment.path(g,'carry'),experiment.ROOT/f'check-{g}.json']
    proof = {}
    batch = {'base':read(experiment.path(g,'carry'))}
    events = {'base':[validate(r,True) for r in batch['base']]}
    cost = 0.
    for mode in ACTIVE:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        events[mode] = [validate(r,True) for r in rows]
        proof[mode] = verify(rows,mode)
        for r,frames in zip(rows,rec['receipts'],strict=True):
            stop.timing.verify(r,frames,experiment.clock(g))
        proof[mode].update(removed=baseline.masks(rows,rec['log'],g),
            reissued=repeat.replay(rows,g,mode,sim.condition),
            actuator=audit.receipts(rows,experiment.alternate(g)))
    ends = {k:stop.settle(rows,experiment.alternate(g)) for k,rows in batch.items()}
    checks = []
    for i,r in enumerate(batch['base']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=experiment.style(g,r['offer']),events={k:v[i] for k,v in events.items()})
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            m.update(full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None),
                     impacts=a['contacts'][:4],diff=baseline.difference(arms['carrier'],a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        checks.append(item)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:baseline.prior.summary(rows,k) for k in ('base',*ACTIVE)}
    for k,s in stats.items():
        s['phases'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==i) for i in range(3)]
        s['by_level'] = [sum(r[k]['hits'] for r in rows if r['level']==v) for v in (.62,.78)]
        print(k,s['hits'],s['reached'],s['by_level'],s['gains'],s['losses'])
    contrasts = {k:baseline.contrast(rows,k,'carrier') for k in ACTIVE[1:]}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
