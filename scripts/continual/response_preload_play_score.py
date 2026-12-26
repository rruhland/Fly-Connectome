"""CL1519. Rebuild decisions independently on the recorded public path."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import response_preload_play as job, renew_motion_score as replay, release_learning_score as score
from .response_preload_play import fit, ROOT, MODES, OFFERS
from .release_learning_score import audit


def rebuild(rows,g,policy):
    mode = policy
    profile = replay.original.arm.Profile()
    table = replay.original.state(profile)
    w = np.array(json.loads(fit.MODEL.read_text())['w'])
    seen = set()
    count = 0
    for r in rows:
        model = replay.pitch.Motor()
        clock = replay.screen.Clock()
        body = replay.original.state(profile)
        np.testing.assert_allclose(r['local_body'],body,atol=1e-10,rtol=0)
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
            p = t.get('preload')
            assert bool(p)==bool(n and mode!='base')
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
                    [n['originalH'],n['h'],n['ratio'],*n['body'],n['blend']],atol=1e-9,rtol=0)
                raw = np.clip(u+delta,-34,34)
                np.testing.assert_array_equal(raw,np.array(n['target'])/replay.STEP)
                if c:
                    np.testing.assert_allclose(c,[log['h'],log['p']],atol=1e-9,rtol=0)
                    assert log['seen']==clock.seen
                    raw = np.clip(u+replay.follow(model,c,body,u,v,ratio,speed),-34,34)
                    np.testing.assert_array_equal(raw,np.array(log['target'])/replay.STEP)
                if p:
                    response = table if mode=='constant' else body
                    bias = np.clip(w@fit.features(h,response),-5,5)
                    np.testing.assert_allclose([h,*response,*bias],[p['h'],*p['body'],*p['b']],atol=1e-9,rtol=0)
                    np.testing.assert_array_equal(raw,np.array(p['raw'])/replay.STEP)
                    lim = 7 if model.period is None else 4
                    add = np.clip(np.floor(raw-u+bias+.5),np.maximum(-8,v-lim),np.minimum(8,v+lim))
                    raw = np.clip(u+add,-34,34)
                    np.testing.assert_array_equal(raw,np.array(p['target'])/replay.STEP)
                np.testing.assert_array_equal(now,np.clip(origin+raw,-34,34)-origin)
            v,u = now-u,now
        data = replay.export.convert(r)
        if data['active'] is not None:
            tape,_ = replay.portable.arc.report.native(data)
            token = replay.identity(r,tape)
            if token not in seen:
                profile.follow(tape,learn=mode!='frozen')
                seen.add(token)
    return count


def read(g,mode):
    return json.loads(gzip.decompress(job.path(g,mode).read_bytes()))


def verify(rows,g,mode):
    with job.condition(g,mode) as run:
        assert [r['offer'] for r in rows]==list(OFFERS)
        assert run.MODE==('frozen' if mode=='frozen' else 'local')
        count = rebuild(rows,g,mode)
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


def grade(row):
    result = score.grade(row)
    end = next((t['obs']['now'] for t in row['trace'] if t['stopped']),float('inf'))
    result['post_expiry'] = sum(h['time']>=end for h in row['contacts'][1:1+result['hits']])
    return result


def group(g):
    arms = {m:read(g,m) for m in MODES}
    checks = {m:verify(rows,g,m) for m,rows in arms.items()}
    result = []
    for i,j in enumerate(OFFERS):
        trials = {m:rows[i] for m,rows in arms.items()}
        if not j:
            assert trials['learned']==trials['frozen']==trials['constant']
        learned = trials['learned']
        changes = {}
        for m,row in trials.items():
            assert row['seed']==learned['seed']
            before = j==0 or (j==1 and m!='base')
            if before:
                assert all(row[k]==learned[k] for k in ('x','cue','warm','idle','prefix'))
            changes[m] = None
            for x,y in zip(learned['trace'],row['trace'],strict=True):
                if before:
                    assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                if x['issued']!=y['issued']:
                    changes[m] = x['i']
                    break
        common = set.intersection(*(audit.interval(r) for r in trials.values()))
        motion = {m:audit.movement(r,common) for m,r in trials.items()}
        axes = {}
        for m,r in trials.items():
            if not common:
                continue
            tr = r['trace'][min(common)-1:max(common)+1]
            axes[m] = {}
            for kind in ('measured','issued'):
                one = audit.motion.score(np.arange(len(tr))/30,[x[kind] for x in tr],audit.motion.AXES)
                axes[m][kind] = {k:y['reversals'] for k,y in one.items() if k!='arm'}
        result.append(dict(seed=learned['seed'],g=g,offer=j,level=learned['level'],style=job.style(g,j),
                      changes=changes,motion=motion,axes=axes,**{m:grade(r) for m,r in trials.items()}))
    return checks,result


def summary(records):
    releases = [r for r in records if r['level'] is not None]
    assert len(releases)==24 and len(records)==28
    stats = {}
    for m in MODES:
        with patch.multiple(score,MODES=MODES,OFFERS=OFFERS):
            s = score.summary(releases,m)
        del s['styles']['spinning']
        s['styles']['inward'] = sum(
            r[m]['hits'] for r in releases if r['style']=='inward')
        s['axes'] = {kind:{k:sum(r['axes'][m][kind][k] for r in releases if m in r['axes'])
                    for k in audit.motion.AXES} for kind in ('measured','issued')}
        s['first'] = [r[m]['hits'] for r in releases if r['offer']==0]
        s['stages'] = np.array(s['offers']).reshape(3,2).sum(1).tolist()
        s['pairs_by_level'] = {str(k):sum(r[m]['hits']>=2 for r in releases if r['level']==k)
                               for k in job.base.LEVEL}
        s['post_expiry'] = sum(r[m]['post_expiry'] for r in records)
        s['wins'] = [r['seed'] for r in releases if r[m]['hits']>r['base']['hits']]
        s['lost'] = [r['seed'] for r in releases if r[m]['hits']<r['base']['hits']]
        s['holds'] = sum(not r[m]['active'] for r in records if r['level'] is None)
        stats[m] = s
    a,b = stats['learned'],stats['base']
    x,y = (z['motion']['measured'] for z in (a,b))
    gain = np.subtract(a['groups'],b['groups'])
    checks = dict(pairs=a['reached'][1]>=b['reached'][1]+2,
                  distributed=bool(gain.sum()>max(0,gain.max())),openings=a['reached'][0]>=b['reached'][0],
                  first=sum(a['first'])>=sum(b['first']),quick=x['fast']<=y['fast'],
                  jerk=x['jerk_per_speed']<=y['jerk_per_speed'],
                  grants=not any(r[m]['invalid'] for r in records for m in MODES),
                  memory=all(a['total']>stats[m]['total'] for m in ('constant','frozen')),
                  restoration=all(a['stages'][2]>=stats[m]['stages'][2] for m in ('constant','frozen')))
    return stats,checks


def main():
    files = [Path(__file__),Path(score.__file__),Path(replay.__file__),Path(audit.__file__),
             Path(audit.motion.__file__),Path(fit.__file__),job.base.ROOT/'results.json']
    generation = 0.
    records,proof = [],[]
    for path,h in json.loads(files[-1].read_text())['pins'].items():
        if path.startswith('scripts/'):
            assert job.base.digest(path)==h
            files.append(Path(path))
    for g in range(4):
        p = ROOT/f'cost-{g}.json'
        cost = json.loads(p.read_text())
        generation += cost['cpu']
        files.append(p)
        for path,h in cost['pins'].items():
            assert job.base.digest(path)==h
            files.append(Path(path))
        checks,rows = group(g)
        proof.append(checks)
        records.extend(rows)
        print(g,checks,flush=True)
    stats,checks = summary(records)
    cpu = dict(play=generation,audit=job.base.cpu())
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(proof=proof,rows=records,stats=stats,checks=checks,cpu=cpu,
                  pins=fit.src.pins(files)),f,allow_nan=False)
        f.write('\n')
    print(checks,cpu)


if __name__=='__main__':
    main()
