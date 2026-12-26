"""CL1530. Independent public-path replay of every active joint decision."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import stopping_play as job, renew_motion_score as replay, response_preload_bounds as bound
from . import setup_lesson_play_score as timing
from .stopping_play import ROOT,MODES,OFFERS,CLOCKS,law
from .response_preload_play_score import audit,score,grade


def rebuild(rows,mode):
    session = law.Session(mode)
    actor_prior = replay.original.arm.Profile()
    count = 0
    for r in rows:
        model = replay.pitch.Motor()
        clock = replay.screen.Clock()
        session.begin()
        np.testing.assert_allclose(r['local_body'],session.body,atol=1e-9,rtol=0)
        np.testing.assert_allclose(actor_prior.model.w,session.profile.model.w,atol=1e-9,rtol=0)
        assert r['local_center'] and abs(r['local_ms']-40.)<1e-9
        origin = np.array(r['prefix']['origin'][1:4])/replay.STEP
        u = v = np.zeros(3)
        revision = None
        for t in r['trace']:
            n,e,o = t['choice'],t['effect'],t['opening']
            assert bool(n)==bool(o and t['started'] and not t['stopped'])
            now = np.array(t['issued'][1:4])/replay.STEP-origin
            c,log = clock.read(t),t.get('renewed')
            assert bool(c)==bool(log)
            p = t.get('braking')
            assert bool(p)==bool(n and mode!='base')
            if t['started']:
                body = session.read(np.array(t['encoder']))
            if not n:
                np.testing.assert_array_equal(now,u)
            else:
                count += 1
                if revision is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revision = e['request']['time'],e['ratio']
                speed = o['rise']/o['ratio']
                at,ratio = revision or (o['time']+2*speed*(.55-o['ratio'])/replay.study.fit.fit.G,.55)
                h = 30*(at-t['obs']['now']-.5)
                model.revised = revision is not None
                delta,blend = model.propose(h,ratio,speed,body,np.zeros(3),u,v,.62)
                assert (model.period is None)==(n['period'] is None)
                np.testing.assert_allclose([h,h+(model.period or 0),ratio,*body,blend],
                    [n['originalH'],n['h'],n['ratio'],*n['body'],n['blend']],atol=1e-8,rtol=0)
                raw = np.clip(u+delta,-34,34)
                np.testing.assert_array_equal(raw,np.array(n['target'])/replay.STEP)
                if c:
                    np.testing.assert_allclose(c,[log['h'],log['p']],atol=1e-9,rtol=0)
                    assert log['seen']==clock.seen
                    raw = np.clip(u+replay.follow(model,c,body,u,v,ratio,speed),-34,34)
                    np.testing.assert_array_equal(raw,np.array(log['target'])/replay.STEP)
                if p:
                    np.testing.assert_array_equal(raw,np.array(p['raw'])/replay.STEP)
                    raw = u+law.safe(raw-u,u,origin)
                    np.testing.assert_array_equal(raw,np.array(p['adjusted'])/replay.STEP)
                np.testing.assert_array_equal(now,np.clip(origin+raw,-34,34)-origin)
            if t['started']:
                session.accept((now-u)*replay.STEP)
            v,u = now-u,now
        data = replay.export.convert(r)
        if data['active'] is not None:
            tape,_ = replay.portable.arc.report.native(data)
            replay.identity(r,tape)
            actor_prior.follow(tape,learn=mode!='fixed')
            np.testing.assert_allclose(actor_prior.model.w,session.profile.model.w,atol=1e-9,rtol=0)
            np.testing.assert_allclose(actor_prior.model.p,session.profile.model.p,atol=1e-9,rtol=0)
        if mode=='reset':
            actor_prior = replay.original.arm.Profile()
    return count


def read(g,clock,mode):
    return json.loads(gzip.decompress(job.path(g,clock,mode).read_bytes()))


def verify(rows,g,clock,mode):
    with job.condition(g,clock,mode,[]) as run:
        assert [r['offer'] for r in rows]==list(OFFERS)
        assert run.MODE==('frozen' if mode in ('fixed','reset') else 'local')
        count = rebuild(rows,mode)
        records = audit.receipts(rows,run.play.job.run.alternate(g))
        camera = run.play.Calibration('online')
        slope = json.loads(run.play.PRIOR.read_text())['slope']
        previous,material = [0.]*5,.62
        for r,item in zip(rows,run.play.offers(g),strict=True):
            key,level,angle,j = item[0]
            assert all(r[k]==v for k,v in key.items())
            assert r['angle']==angle and r['level']==level and r['release_z']==.001*job.HEIGHTS[g][j]
            assert r['role']=='online' and len(r['warm'])==int(j==0)
            assert r['framing']['applied']==0 and not r['calibration']
            assert r['x']['views'] is None and not r['x']['q']
            cue = camera.read(r['x'])
            lesson = run.play.throw.learn(r['detections'],slope)
            assert cue==r['cue'] and lesson==r['lesson']
            camera.update(r['x'],cue,lesson,r['prefix']['origin'])
            optical = run.memory.observe(r['detections'],[(t['obs']['now'],t['encoder']) for t in r['trace']])
            assert r['material_prior']==material and r['material_lesson']==optical
            material = run.memory.update(material,optical)
            audit.readiness(r,previous)
            previous = r['trace'][-1]['issued']
    return count,records


def combine(batch,trial):
    active = set.intersection(*(audit.interval(r) for r in batch.values()))
    reference = batch['instant']
    motion,changes,abrupt,axes = {},{},{},{}
    for mode,row in batch.items():
        assert row['seed']==reference['seed'] and row['level']==reference['level']
        equal = trial==0 or (trial==1 and mode=='reset')
        if equal:
            assert all(row[k]==reference[k] for k in ('x','cue','warm','idle','prefix'))
        changes[mode] = None
        for x,y in zip(reference['trace'],row['trace'],strict=True):
            if equal:
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
            if x['issued']!=y['issued']:
                changes[mode] = x['i']
                break
        if trial==0 and mode=='reset':
            assert changes[mode] is None
        abrupt[mode] = bound.count(row)
        if mode!='base':
            assert not abrupt[mode]
        motion[mode] = audit.movement(row,active)
        if active:
            tr = row['trace'][min(active)-1:max(active)+1]
            axes[mode] = {}
            for kind in ('measured','issued'):
                s = audit.motion.score(np.arange(len(tr))/30,[t[kind] for t in tr],audit.motion.AXES)
                axes[mode][kind] = {k:y['reversals'] for k,y in s.items() if k!='arm'}
    return dict(seed=reference['seed'],offer=trial,level=reference['level'],motion=motion,changes=changes,
                abrupt=abrupt,axes=axes,**{k:grade(r) for k,r in batch.items()})


def group(g,clock,receipts):
    arms = {m:read(g,clock,m) for m in MODES}
    checks = {m:verify(rows,g,clock,m) for m,rows in arms.items()}
    for m,rows in arms.items():
        for row,receipt in zip(rows,receipts[m],strict=True):
            timing.verify(row,receipt,clock)
    result = []
    for i,j in enumerate(OFFERS):
        pair = {m:rows[i] for m,rows in arms.items()}
        item = combine(pair,j)
        shared = audit.interval(pair['instant']) & audit.interval(pair['base'])
        item['paired'] = {m:audit.movement(pair[m],shared) for m in ('instant','base')}
        item.update(g=g,style=job.style(g,j))
        result.append(item)
    return checks,result


def grade_all(rows,mode):
    live = [r for r in rows if r['level'] is not None]
    counts = np.array([r[mode]['hits'] for r in live],int)
    with patch.multiple(score,MODES=MODES,OFFERS=OFFERS):
        s = score.motion(live,mode)
    a = dict(hits=int(counts.sum()),median=float(np.median(counts)),runs=counts.tolist(),
             reached=[int((counts>=n).sum()) for n in (1,2,3,4,8)],
             groups=counts.reshape(4,4).sum(1).tolist(),offers=counts.reshape(4,4).sum(0).tolist(),
             changes=sum(r['changes'][mode] is not None for r in live),motion=s,
             gains=[r['seed'] for r in live if r[mode]['hits']>r['base']['hits']],
             losses=[r['seed'] for r in live if r[mode]['hits']<r['base']['hits']],
             abrupt=sum(len(r['abrupt'][mode]) for r in live),
             post_expiry=sum(r[mode]['post_expiry'] for r in rows),
             held=sum(r[mode]['active'] for r in rows if r['level'] is None),
             grants=sum(r[mode]['invalid'] for r in rows),
             active=sum(r[mode]['active'] for r in live),
             axes={kind:{k:sum(r['axes'][mode][kind][k] for r in live if mode in r['axes'])
                   for k in audit.motion.AXES} for kind in ('measured','issued')},
             thresholds=np.sum([r[mode]['thresholds'] for r in live],0).tolist())
    if mode in ('instant','base'):
        with patch.object(score,'MODES',('instant','base')):
            a['paired'] = score.motion([dict(r,motion=r['paired']) for r in live],mode)
    return a


def criteria(stats):
    a,b = stats['instant'],stats['base']
    x,y = a['paired']['measured'],b['paired']['measured']
    def left(other):
        d = np.subtract(a['groups'],stats[other]['groups'])
        return int(d.sum()-max(0,max(d)))
    return dict(guard=a['abrupt']==0,hold=all(not s['held'] and not s['grants'] for s in stats.values()),
                speed=abs(x['speed']/y['speed']-1)<=.1,rapid=x['fast']<=y['fast'],
                jerk=x['jerk_per_speed']<=y['jerk_per_speed'],hits=a['hits']>=b['hits'],
                preserved=not a['losses'],pairs=a['reached'][1]>=b['reached'][1],
                restore=a['offers'][-1]>=b['offers'][-1],
                beyond_best={m:left(m) for m in ('guard','fixed','reset')})


def main():
    prior = job.base.ROOT/'results.json'
    files = [Path(__file__),prior]
    files.extend(Path(m.__file__) for m in (score,replay,bound,audit,audit.motion,timing,law,law.response))
    for path,h in json.loads(prior.read_text())['pins'].items():
        if path.startswith('scripts/'):
            assert job.base.digest(path)==h
            files.append(Path(path))
    costs,results = [],{}
    for clock in CLOCKS:
        proof,records = [],[]
        for g in range(4):
            src = ROOT/f'cost-{g}.json'
            data = json.loads(src.read_text())
            if clock==CLOCKS[0]:
                files.append(src)
                costs.append(data['cpu'])
                for path,h in data['pins'].items():
                    assert job.base.digest(path)==h
                    files.append(Path(path))
            checks,rows = group(g,clock,data['receipts'][clock])
            proof.append(checks)
            records.extend(rows)
            print(clock,g,checks,flush=True)
        stats = {m:grade_all(records,m) for m in MODES}
        results[clock] = dict(rows=records,proof=proof,stats=stats,criteria=criteria(stats))
        print(clock,{m:s['hits'] for m,s in stats.items()},flush=True)
    shared = {}
    for mode in MODES:
        n = moved = 0
        for g in range(4):
            for a,b in zip(read(g,'locked',mode),read(g,'uniform',mode),strict=True):
                matches = timing.match(a,b)
                n += matches['shared']
                moved += matches['delta'] is not None
        shared[mode] = dict(matches=n,moved=moved)
    cpu = dict(play=sum(costs),audit=job.base.cpu())
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=results,shared=shared,cpu=cpu,pins=law.source.pins(files)),f,allow_nan=False)
        f.write('\n')
    print(cpu)


if __name__=='__main__':
    main()
