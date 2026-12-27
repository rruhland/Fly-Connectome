"""CL1705. Reconstruct decisions, public feedback and observed motion."""
import json
from pathlib import Path
import sys

import numpy as np

from . import ready_position_trial as sim, opening_tree_score as old
from .ready_position_trial import ROOT,MODES,roster,src,gap
from .opening_tree_score import read,stop,audit,repeat,baseline,validate,past
from .motor_recourse_score import STEP,G,run,job,study
from .opening_margin import count


def verify(rows,mode):
    """Independently recover the decision and rate from public inputs."""
    session = job.law.Session('instant')
    seed = sim.estimate(rows[0],mode,sim.learned())
    if mode!='prior':
        # Independent check with the extra settled receipt, as in CL1704.
        z = rows[0]
        p = z['prefix']['prep']
        u = np.array([t['issued'][1:4] for t in [z['idle'][-1],*p]])/STEP
        q = np.array([t['encoder'][1:4] for t in p]+[z['trace'][0]['encoder']])/STEP
        initial = sim.train.initial(u,q,sim.learned())[4,:24].reshape(3,8)
        if mode=='reverse':
            initial = initial[[1,0,2]]
        np.testing.assert_array_equal(seed,initial.ravel())
    base = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    fit = past.values.model([])
    decisions = changes = updates = 0
    duplicates = []
    for row in rows:
        if not row["offer"] or mode=="reset":
            session = job.law.Session("instant")
            session.profile.model.w[:] = seed
            imported = sim.local_pitch.arm.Profile()
            imported.model.w[:] = seed
        o = np.array(row['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        session.begin()
        # The Python import cache rejects duplicate tapes. The active JS observer
        # receives every actual movement, including a repeat. Check both states.
        np.testing.assert_allclose(row['local_body'],sim.local_pitch.state(imported),atol=1.e-8,rtol=0)
        active_tape = []
        initial_updates = session.profile.updates
        revision = None
        for t,age in zip(row['trace'],run.ages(row),strict=True):
            now = np.array(t['issued'][1:4])/STEP-o
            if t['started']:
                body = session.read(np.array(t['encoder']))
            c,m,a = t['choice'],t.get('rateReadout'),t.get('recourse')
            assert bool(a)==bool(c)==bool(m)==(t['started'] and not t['stopped'])
            if c:
                b,e = t['opening'],t['effect']
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = b['rise']/b['ratio']
                time,ratio = revision or (b['time']+2*speed*(.55-b['ratio'])/G,.55)
                h = (time-t['obs']['now']-.5)*30
                limit = 4 if revision and h<=0 else 7
                assert m['limit']==limit==(7 if c['period'] is None else 4)
                raw = run.fit.input_vector(h,speed,body,ratio,o,ratio!=.55)@base
                i,j = 20,95 if ratio>.71 else 0
                assert (a['a'],a['b'])==(i,j if revision else None)
                vector,centers = (fit['late'][j],study.LATE) if revision else (fit['early'][i],study.EARLY)
                extra = study.basis([h],centers)[0]@vector
                np.testing.assert_allclose([*raw,h,speed,ratio,*body,extra],
                    [*m['raw'],m['h'],m['speed'],m['ratio'],*m['body'],a['extra']],atol=1.e-8,rtol=0)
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
                active_tape.append((t['obs']['now'],now*STEP,t['encoder']))
            v,u = now-u,now
        updates += session.profile.updates-initial_updates
        if len(active_tape)>=2 and mode!='reset':
            history = [((t-active_tape[0][0])*1000,tuple(u),tuple(np.subtract(q,active_tape[0][2])))
                       for t,u,q in active_tape]
            if sim.local_pitch.arm.fingerprint(history) in imported.past:
                duplicates.append(row['seed'])
            else:
                imported.follow(history)
    return dict(decisions=decisions,changes=changes,updates=updates,duplicates=duplicates)


def difference(x,y,first):
    # Initial learned response can differ before the first issued change.
    if first:
        assert all(x[k]==y[k] for k in ('warm','idle','prefix','cue'))
    for a,b in zip(x['trace'],y['trace'],strict=True):
        if first:
            assert all(a[k]==b[k] for k in ('obs','encoder','measured'))
        if a['issued']!=b['issued']:
            return a['i']
    return None


def block(g):
    files = [Path(m.__file__) for m in (sim,old,past,past.study,past.values,past.study.motor,baseline,
                past.carrier,repeat,stop,audit,past.job.law,past.run)]
    timing = roster.ROOT/f'cost-flex-{g}.json'
    clock = json.loads(timing.read_bytes())['receipts']
    files.extend([Path(__file__),timing,Path(sim.train.__file__),
                  Path(roster.__file__),Path(__file__).with_name('opening_margin.py')])
    files.extend([sim.TRAIN,Path(sim.local_pitch.arm.__file__)])
    proof,batch,ends = {},{},{}
    cost = 0.
    for mode in MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,rec['pins'])))==rec['pins']
        cost += rec['cpu']
        batch[mode] = rows = read(p)
        proof[mode] = verify(rows,mode)
        with sim.config(),sim.active.config(),roster.config():
            for r,frames,ref in zip(rows,rec['receipts'],clock,strict=True):
                old.check_age(frames,ref,sim.AGE[g])
                assert r['angle']==sim.ANGLES[g][0]
                stop.timing.verify(r,frames,gap.clock(g))
                if r['offer']==8:
                    assert not any(t['started'] for t in r['trace'])
            proof[mode].update(removed=baseline.masks(rows,rec['log'],g))
        proof[mode].update(reissued=repeat.replay(rows,g,mode,sim.condition),
                actuator=audit.receipts(rows,roster.alternate(g)))
        ends[mode] = stop.settle(rows,roster.alternate(g))
    checks = []
    for i,r in enumerate(batch['prior']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common),
                    kind=roster.style(g,r['offer']),events={},launch=None)
        if r['offer']!=8:
            v,w = sim.launch(r['seed'])
            item['launch'] = [v,*w]
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            item['events'][k] = validate(a,True)
            m = baseline.grade(a,common,ends[k][i])
            full = audit.interval(a)
            choices = [t['recourse'] for t in a['trace'] if t.get('recourse')]
            assert m['hits']==count(a,45)
            m.update(high=count(a,50),full_motion=audit.movement(a,full),active_length=len(full),
                     expiry=next((t['i'] for t in a['trace'] if t['stopped']),None),
                     choice=[choices[-1]['a'],choices[-1]['b']] if choices else None,
                     impacts=a['contacts'][:4],diff=difference(r,a,i==0))
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        if i==0:
            for mode in ('reset',):
                assert [t['issued'] for t in arms[mode]['trace']]==[t['issued'] for t in arms['ready']['trace']]
        item['base'] = item['prior']
        checks.append(item)
    print('verified',g,proof,flush=True)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+past.job.base.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:baseline.prior.summary(rows,k) for k in MODES}
    for k,s in stats.items():
        s['phases'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==i) for i in range(3)]
        s['by_level'] = [sum(r[k]['hits'] for r in rows if r['level']==v) for v in (.60,.62,.78,.80)]
        s['high'] = sum(r[k]['high'] for r in rows)
        print(k,s['hits'],s['reached'],s['by_level'],s['motion']['measured']['fast'],s['phases'])
    contrasts = {k:baseline.contrast(rows,'ready',k) for k in MODES if k!='ready'}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,contrasts=contrasts,cpu=sum(d['cpu'] for d in data)+past.job.base.cpu(),
                  pins=src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
