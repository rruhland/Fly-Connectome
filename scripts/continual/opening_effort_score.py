"""CL1648. Recompute public target rates, image timing and subsequent motion."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import opening_effort as sim, waiting_flight_score as prior
from .opening_effort import ROOT, job, active, fit, cap
from .waiting_flight_score import repeat, stop, audit
from .stopping_play_score import replay

STEP = audit.STEP
G = replay.study.fit.fit.G
MODES = ('base', *sim.MODES)


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def approach_request(w,h,speed,body,u,v):
    # The learned pre-transition readout has identical single and pair heads.
    x = np.exp(-.5*((np.arange(-9,10,2)-h)/1.75)**2)
    a,b,c,d = w[:40].reshape(4,10)@x
    y = a+b*(.55-.61)/.09+c*np.clip((speed-2.1)/.35,-2,2)
    y += w[40]*u.mean()/18
    z = y+d*np.clip((np.array(body)-.45)/.32,-1.5,1.5)+w[41]*(u-u.mean())/12+w[42]*v/8
    return np.clip(np.floor(z+.5),np.maximum(-8,v-7),np.minimum(8,v+7))


def verify(rows,mode):
    session = job.law.Session('instant')
    decisions = restricted = 0
    for r in rows:
        model = replay.pitch.Motor()
        clock = replay.screen.Clock()
        session.begin()
        np.testing.assert_allclose(session.body,r['local_body'],atol=1.e-8,rtol=0)
        origin = np.array(r['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        revision = None
        for t,age in zip(r['trace'],stop.batch.ages(r),strict=True):
            c,o,e = t['choice'],t['opening'],t['effect']
            now = np.array(t['issued'][1:4])/STEP-origin
            if t['started']:
                body = session.read(np.array(t['encoder']))
            late = clock.read(t)
            info = t.get('effort')
            if c:
                decisions += 1
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = o['rise']/o['ratio']
                at,ratio = revision or (o['time']+2*speed*(.55-o['ratio'])/G,.55)
                h = 30*(at-t['obs']['now']-.5)
                early = 30*(o['time']-2*o['rise']/G-t['obs']['now']-.5)
                model.revised = revision is not None
                d,blend = model.propose(h,ratio,speed,body,np.zeros(3),u,v,.62)
                np.testing.assert_allclose([h,ratio,blend,*body],
                    [c['originalH'],c['ratio'],c['blend'],*c['body']],atol=1.e-8,rtol=0)
                d = np.asarray(d)
                np.testing.assert_array_equal((u+d)*STEP,c['target'])
                if late:
                    d = np.clip(u+replay.follow(model,late,body,u,v,ratio,speed),-34,34)-u
                assert bool(info)==(mode!='base' and early>=0)
                if info:
                    restricted += 1
                    assert abs(info['h']-early)<1.e-8 and not late and not revision
                    np.testing.assert_array_equal(info['plain'],d)
                    req = d if mode=='ease' else approach_request(model.w,early,speed,body,u,v)
                    np.testing.assert_array_equal(info['request'],req)
                    d = np.clip(req,v-2,v+2)
                    np.testing.assert_array_equal(info['rates'],d)
                np.testing.assert_array_equal((u+d)*STEP,t['braking']['raw'])
                adjusted = job.law.safe(d,u,origin)
                vb = t['visionBound']
                np.testing.assert_array_equal((u+adjusted)*STEP,vb['raw'])
                assert abs(age-vb['age'])<1.e-8
                if age>.120-1/30:
                    adjusted = np.clip(adjusted,-4,4)
                np.testing.assert_array_equal(u+adjusted,now)
                assert abs(adjusted-v).max()<=(2 if info else 7 if c['period'] is None else 4)
            else:
                assert not info
                np.testing.assert_array_equal(now,u)
            if t['started']:
                session.accept((now-u)*STEP)
            v,u = now-u,now
    return dict(decisions=decisions,restricted=restricted,updates=session.profile.updates)


def first_diff(a,b,identical):
    for x,y in zip(a['trace'],b['trace']):
        if identical:
            assert all(x[k]==y[k] for k in ('obs','measured','encoder','started','stopped'))
        if x['issued']!=y['issued']:
            if identical:
                assert y.get('effort')
            return x['i']
    assert not identical or len(a['trace'])==len(b['trace'])
    return None


def block(g):
    files = [Path(__file__),Path(sim.__file__),Path(prior.__file__),Path(repeat.__file__),
             Path(stop.__file__),Path(stop.batch.__file__),Path(job.law.__file__),Path(audit.__file__),
             Path(replay.__file__),Path(replay.pitch.__file__),replay.pitch.WEIGHTS,
             replay.pitch.WEIGHTS.parents[1]/'cl1386_return_play'/'policy.json']
    with active.config('mixed') as clock,job.condition(g,clock,'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
    proof, batch = {}, {}
    cost = 0.
    for mode in MODES:
        if mode=='base':
            f,p = cap.ROOT/f'cost-mixed-{g}.json',cap.path(g,'mixed')
        else:
            f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        assert fit.src.pins(list(map(Path,rec['pins'])))==rec['pins']
        batch[mode] = rows = read(p)
        proof[mode] = verify(rows,mode)
        for r,frames in zip(rows,rec['receipts'],strict=True):
            stop.timing.verify(r,frames,clock)
        if mode!='base':
            cost += rec['cpu']
            proof[mode]['reissued'] = repeat.replay(rows,g,mode,sim.condition)
        proof[mode]['actuator'] = audit.receipts(rows,mechanics)
    ends = {k:stop.settle(seq,mechanics) for k,seq in batch.items()}
    checks = []
    for i,r in enumerate(batch['base']):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common))
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer','sign'))
            if not i:
                assert all(a[n]==r[n] for n in ('prefix','warm','idle','local_body','cue'))
            m = prior.measure(a,'base',common,ends[k][i])
            m['diff'] = first_diff(r,a,i==0)
            m['impacts'] = [{key:c[key] for key in ('time','speed','rise','radius')}
                            for c in a['contacts'][:4]]
            assert not m['excess'] and (not m['end'] or m['end']['pitch']<=4)
            item[k] = m
        checks.append(item)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+job.base.cpu(),pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


def summary(rows,mode):
    stat = prior.summary(rows,mode)
    active = [r[mode] for r in rows if r[mode]['active']]
    first = [r['impacts'][0] for r in active]
    return dict(stat,first_mm_s=np.quantile([1000*c['speed'] for c in first],[0,.5,1]).tolist(),
                first_rise_mm=float(np.mean([1000*c['rise'] for c in first])),
                levels={str(l):sum(r[mode]['hits'] for r in rows if r['level']==l) for l in (.62,.84)},
                ordinary=sum(r['contacts'] for r in active),
                opening_steps=[r['diff'] for r in active],
                phases=[sum(r[mode]['hits'] for r in rows if r['offer']//2==j) for j in range(3)])


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:summary(rows,k) for k in MODES}
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                  pins=fit.src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')
    for k,s in stats.items():
        print(k,s['hits'],s['reached'],s['gains'],s['losses'])


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
