"""CL1639. Independently reconstruct rate commands on active histories."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import rate_feedback as sim, waiting_flight_score as prior
from .rate_feedback import ROOT,job,active,fit,cap,train
from .waiting_flight_score import repeat,stop,audit

STEP = audit.STEP
MODES = ('base','cap',*sim.MODES)


def verify(rows,mode):
    session = job.law.Session(mode)
    w = np.array(json.loads((train.ROOT/'fit.json').read_bytes())['models']['free']['w'])
    decisions = changes = 0
    for row in rows:
        o = np.array(row['prefix']['origin'][1:4])/STEP
        u = v = np.zeros(3)
        session.begin()
        np.testing.assert_allclose(row['local_body'],session.body,atol=1.e-8,rtol=0)
        revision = None
        for t,age in zip(row['trace'],stop.batch.ages(row),strict=True):
            now = np.array(t['issued'][1:4])/STEP-o
            if t['started']:
                body = session.read(np.array(t['encoder']))
            c,m = t['choice'],t.get('rateReadout')
            assert bool(c)==bool(m)==(t['started'] and not t['stopped'])
            if c:
                b,e = t['opening'],t['effect']
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = b['rise']/b['ratio']
                time,ratio = revision or (b['time']+2*speed*(.55-b['ratio'])/stop.old.replay.study.fit.fit.G,.55)
                h = (time-t['obs']['now']-.5)*30
                limit = 4 if revision and h<=0 else 7
                assert m['limit']==limit==(7 if c['period'] is None else 4)
                raw = train.input_vector(h,speed,body,ratio,o,ratio!=.55)@w
                np.testing.assert_allclose([*raw,h,speed,ratio,*body,h,*body],
                  [*m['raw'],m['h'],m['speed'],m['ratio'],*m['body'],c['originalH'],*c['body']],
                  atol=1.e-8,rtol=0)
                expected = np.clip(np.floor(raw+.32*v-.10*u+.5),np.maximum(-8,v-limit),np.minimum(8,v+limit))
                np.testing.assert_array_equal(expected,m['d'])
                np.testing.assert_array_equal(t['braking']['raw'],(u+expected)*STEP)
                d = train.advance(raw,u,v,o,limit,False)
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
    files = [Path(__file__),Path(prior.__file__),Path(stop.__file__),Path(repeat.__file__),
             Path(sim.__file__),Path(stop.batch.__file__),Path(job.law.__file__),
             Path(audit.__file__),Path(job.law.response.__file__)]
    base,_,_ = prior.ref.source(g,'mixed','base',files)
    batch = {'base':base,'cap':json.loads(gzip.decompress(cap.path(g,'mixed').read_bytes()))}
    files.extend([cap.path(g,'mixed'),cap.ROOT/'results.json'])
    with active.config('mixed') as clock,job.condition(g,clock,'instant',[]) as src:
        mechanics = src.play.job.run.alternate(g)
    proof = {}
    cost = 0.
    for mode in sim.MODES:
        f,p = ROOT/f'cost-{mode}-{g}.json',sim.path(g,mode)
        files.extend((f,p))
        rec = json.loads(f.read_bytes())
        cost += rec['cpu']
        assert fit.src.pins(list(map(Path,rec['pins'])))==rec['pins']
        batch[mode] = rows = json.loads(gzip.decompress(p.read_bytes()))
        proof[mode] = verify(rows,mode)
        for r,frames in zip(rows,rec['receipts'],strict=True):
            stop.timing.verify(r,frames,clock)
        proof[mode].update(reissued=repeat.replay(rows,g,mode,sim.condition),
                           actuator=audit.receipts(rows,mechanics))
    ends = {k:stop.settle(seq,mechanics) for k,seq in batch.items()}
    checks = []
    for i,r in enumerate(base):
        arms = {k:v[i] for k,v in batch.items()}
        common = set.intersection(*(audit.interval(b) for b in arms.values()))
        item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],group=g,common=len(common))
        for k,a in arms.items():
            assert all(a[n]==r[n] for n in ('level','seed','angle','release_z','offer'))
            if i==0:
                assert all(a[n]==r[n] for n in ('prefix','warm','idle','local_body','cue'))
                for x,y in zip(r['trace'],a['trace'],strict=True):
                    assert all(x[n]==y[n] for n in ('obs','encoder','measured','started','stopped'))
                    if x['issued']!=y['issued']:
                        break
            item[k] = prior.measure(a,'base',common,ends[k][i])
        item['first_diff'] = next((x['i'] for x,y in zip(arms['instant']['trace'],arms['fixed']['trace'],strict=True)
                                  if x['issued']!=y['issued']),None)
        checks.append(item)
    with (ROOT/f'check-{g}.json').open('x') as f:
        json.dump(dict(rows=checks,proof=proof,cpu=cost+job.base.cpu(),pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')


def finalize():
    files = [ROOT/f'check-{g}.json' for g in range(4)]
    data = [json.loads(f.read_bytes()) for f in files]
    rows = [r for d in data for r in d['rows']]
    assert len({r['seed'] for r in rows})==len(rows)==28
    stats = {k:prior.summary(rows,k) for k in MODES}
    for k in stats:
        stats[k]['ordinary'] = sum(r[k]['contacts'] for r in rows if r['level'] is not None)
        stats[k]['periods'] = [sum(r[k]['hits'] for r in rows if r['offer']//2==j) for j in range(3)]
        print(k,stats[k])
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(stats=stats,cpu=sum(d['cpu'] for d in data)+job.base.cpu(),
                pins=fit.src.pins([*files,Path(__file__)])),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        block(int(sys.argv[1]))
    else:
        finalize()
