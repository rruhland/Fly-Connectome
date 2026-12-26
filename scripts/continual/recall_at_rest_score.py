"""CL1540. Audit public response lessons and active control under blinded setup switches."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import recall_at_rest as job, stopping_play_score as checks
from .recall_at_rest import ROOT, MODES, CLOCKS, OFFERS, law
from .stopping_play_score import replay, audit, bound, score, grade, timing


def certify_memory(clock):
    """Independently replay all active command changes in the four donor drops."""
    session = law.Session('instant')
    entries = []
    history = job.memory(clock)
    seeds = []
    for g in range(4):
        row = job.read(job.donor(g,clock))[0]
        assert row['offer']==0 and row['level']==.62
        seeds.append(row['seed'])
        other = law.Session('instant')
        origin = np.array(row['prefix']['origin'][1:4])
        for state in (session,other):
            state.begin()
            old = origin
            for item in row['trace']:
                if item['started']:
                    state.read(np.array(item['encoder']))
                    now = np.asarray(item['issued'][1:4])
                    state.accept(now-old)
                    old = now
        held = row['trace'][0]
        cue = (np.r_[origin,origin-held['encoder']]/law.STEP).tolist()
        entries.append(dict(key=cue,body=law.active.state(other.profile)))
    assert entries==history['entries']
    assert law.active.state(session.profile)==history['pooled']
    return history,seeds


def lookup(trace,history,mode):
    r = trace[0]
    assert not r['started'] and not r['obs']['allowed']
    assert all('lookup' not in s for s in trace[1:])
    ref = np.array(r['issued'][1:4])
    cue = np.r_[ref,ref-r['encoder']]/law.STEP
    d = [float(np.square(e['key']-cue).sum()) for e in history['entries']]
    j = int(np.argmin(d))
    body = history['entries'][j]['body'] if mode=='nearest' else history[mode]
    result = dict(key=cue.tolist(),d=d,nearest=j,body=body)
    assert result==r['lookup']
    return result


def rebuild(row,body):
    # Keep CL1530's full public decision replay. Inject the independently
    # recovered constant body only after verifying the original startup prior.
    session = law.Session('fixed')
    assert law.active.state(session.profile)==row['local_body']
    begin = session.begin
    def use_body():
        begin()
        session.body = body
    session.begin = use_body
    with patch.object(law,'Session',lambda _:session):
        return checks.rebuild([dict(row,local_body=body)],'fixed')


def opening_range(row,entries):
    """Before the first command difference, test all possible response readouts.

    On a common prefix each joint depends on only its own clipped scalar,
    linearly before monotone rounding, clipping and the bounded transition.
    The first two pitch heads have identical coefficients. Both endpoints
    therefore delimit every possible step, even if the coefficient is negative.
    """
    weights = json.loads(law.pitch.BASE.read_text())['motor']
    assert weights['one']==weights['pair']
    origin = np.array(row['prefix']['origin'][1:4])/law.STEP
    model = replay.pitch.Motor()
    u = v = np.zeros(3)
    result = []
    for t in row['trace']:
        c = t['choice']
        if not c:
            continue
        if c['period'] is not None or t.get('renewed'):
            break
        speed = t['opening']['rise']/t['opening']['ratio']
        def step(body):
            delta,_ = model.propose(c['h'],c['ratio'],speed,body,np.zeros(3),u,v,.62)
            return law.safe(np.array(delta),u,origin)
        a,b = step([-1.]*3),step([1.]*3)
        actual = np.asarray(t['issued'][1:4])/law.STEP-origin-u
        np.testing.assert_array_equal(step(c['body']),actual)
        lower,upper = np.minimum(a,b),np.maximum(a,b)
        assert np.all((lower<=actual)&(actual<=upper))
        result.append(dict(i=t['i'],lo=lower.tolist(),hi=upper.tolist(),step=actual.tolist(),
                           stored=[step(e['body']).tolist() for e in entries]))
        if (lower!=upper).any():
            break
        v,u = actual,u+actual
    return result


def verify(rows,g,clock,mode,receipts,history):
    with job.condition(g,clock,mode,[],history) as run:
        assert [r['offer'] for r in rows]==list(OFFERS) and run.MODE=='frozen'
        records = audit.receipts(rows,run.play.job.run.alternate(g))
        camera = run.play.Calibration('online')
        slope = json.loads(run.play.PRIOR.read_text())['slope']
        previous = [0.]*5
        decisions = 0
        for r,item,receipt in zip(rows,run.play.offers(g),receipts,strict=True):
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
            audit.readiness(r,previous)
            previous = r['trace'][-1]['issued']
            timing.verify(r,receipt,clock)
            selected = lookup(r['trace'],history,mode)
            decisions += rebuild(r,selected['body'])
            assert not bound.count(r)
    return dict(decisions=decisions,receipts=records)


def change(a,b):
    first = a['offer']==0
    if first:
        assert all(a[k]==b[k] for k in ('warm','idle','prefix','x','cue'))
    for x,y in zip(a['trace'],b['trace'],strict=True):
        if first:
            assert x['obs']==y['obs'] and x['encoder']==y['encoder']
        if x['issued']!=y['issued']:
            return x['i']
    return None


def first_difference(a,b,field):
    return next((x['i'] for x,y in zip(a['trace'],b['trace'],strict=True) if x[field]!=y[field]),None)


def combine(rows,g,entries):
    a = rows['nearest']
    active = set.intersection(*(audit.interval(r) for r in rows.values()))
    out = dict(seed=a['seed'],g=g,offer=a['offer'],level=a['level'],style=job.style(g,a['offer']),
               motion={},changes={},opening=opening_range(a,entries),axes={},effects={})
    for mode,r in rows.items():
        assert r['seed']==a['seed'] and r['level']==a['level']
        tick = change(a,r)
        out['changes'][mode] = tick
        if a['offer']==0:
            out['effects'][mode] = dict(command=tick,
                encoder=first_difference(a,r,'encoder'),arm=first_difference(a,r,'measured'),
                first_contact=bool(a['contacts'] and r['contacts'] and a['contacts'][0]==r['contacts'][0]),
                second_contact=bool(len(a['contacts'])>1 and len(r['contacts'])>1
                                    and a['contacts'][1]==r['contacts'][1]))
        out['motion'][mode] = audit.movement(r,active)
        info = r['trace'][0]['lookup']
        details = grade(r)
        details.update(body=info['body'],lookup=info)
        out[mode] = details
        if active:
            tr = r['trace'][min(active)-1:max(active)+1]
            out['axes'][mode] = {}
            for kind in ('issued','measured'):
                s = audit.motion.score(np.arange(len(tr))/30,[t[kind] for t in tr],audit.motion.AXES)
                out['axes'][mode][kind] = {k:x['reversals'] for k,x in s.items() if k!='arm'}
    return out


def summary(rows,mode):
    live = [r for r in rows if r['level'] is not None]
    n = np.array([r[mode]['hits'] for r in live])
    with patch.object(score,'MODES',MODES):
        motion = score.motion(live,mode)
    return dict(hits=int(n.sum()),median=float(np.median(n)),runs=n.tolist(),
                first=n[::2].tolist(),next=n[1::2].tolist(),
                reached=[int((n>=m).sum()) for m in (1,2,3,4,8)],
                thresholds=np.sum([r[mode]['thresholds'] for r in live],0).tolist(),
                held=sum(r[mode]['active'] for r in rows if r['level'] is None),
                invalid=sum(r[mode]['invalid'] for r in rows),
                active=sum(r[mode]['active'] for r in live),
                late=sum(r[mode]['post_expiry'] for r in live),motion=motion,
                axes={kind:{k:sum(r['axes'][mode][kind][k] for r in live if mode in r['axes'])
                            for k in audit.motion.AXES} for kind in ('measured','issued')})


def compare(rows,stats,mode):
    a,b = stats['nearest'],stats[mode]
    x,y = a['motion']['measured'],b['motion']['measured']
    d = np.subtract(a['first'],b['first'])
    first = [r for r in rows if r['offer']==0]
    moved = [r for r in first if r['changes'][mode] is not None]
    def diff(r):
        return r['nearest']['hits']-r[mode]['hits']
    tests = dict(distributed=int(d.sum()-max(0,max(d)))>0,interrupted=bool(d[:-1].sum()>0),
                 following=sum(a['next'])>=sum(b['next']),
                 preserved=not any(r[mode]['hits'] and not r['nearest']['hits'] for r in rows),
                 activated=not any(r[mode]['active'] and not r['nearest']['active'] for r in rows),
                 held=not a['held'] and not a['invalid'],speed=abs(x['speed']/y['speed']-1)<=.1,
                 rapid=x['fast']<=y['fast'],jerk=x['jerk_per_speed']<=y['jerk_per_speed'])
    return dict(first_delta=d.tolist(),changes=len(moved),gains=[r['seed'] for r in rows if diff(r)>0],
                losses=[r['seed'] for r in rows if diff(r)<0],
                lag_reads=[r['changes'][mode]-r['opening'][0]['i'] for r in moved],
                tests=tests,passed=all(tests.values()))


def main():
    prior = job.source.ROOT/'results.json'
    files = {Path(__file__),prior,Path('tests/test_recall_at_rest.py'),law.pitch.BASE,law.pitch.FOLLOW}
    files.update(Path(m.__file__) for m in (checks,replay,score,audit,bound,timing,audit.motion))
    for name,h in json.loads(prior.read_text())['pins'].items():
        if name.startswith('scripts/') or any(name==str(job.donor(g,c)) for c in CLOCKS for g in range(4)):
            assert job.base.digest(name)==h
            files.add(Path(name))
    costs = []
    for g in range(4):
        p = ROOT/f'cost-{g}.json'
        cost = json.loads(p.read_text())
        files.add(p)
        costs.append(cost)
        for name,h in cost['pins'].items():
            assert job.base.digest(name)==h
            files.add(Path(name))
    panels = {}
    for clock in CLOCKS:
        history,seeds = certify_memory(clock)
        rows,proof = [],[]
        for g in range(4):
            arms = {m:job.read(job.path(g,clock,m)) for m in MODES}
            receipts = costs[g]['receipts'][clock]
            proof.append({m:verify(arms[m],g,clock,m,receipts[m],history) for m in MODES})
            for j in range(len(OFFERS)):
                item = combine({m:arms[m][j] for m in MODES},g,history['entries'])
                assert item['seed'] not in seeds
                rows.append(item)
        stats = {m:summary(rows,m) for m in MODES}
        contrast = {m:compare(rows,stats,m) for m in MODES[1:]}
        panels[clock] = dict(proof=proof,donors=seeds,history=history,rows=rows,stats=stats,contrast=contrast)
        print(clock,{m:s['runs'] for m,s in stats.items()},contrast,flush=True)
    cpu = dict(play=sum(c['cpu'] for c in costs),audit=job.base.cpu())
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(cpu=cpu,panels=panels,pins=law.source.pins(files)),f,allow_nan=False)
        f.write('\n')
    print(cpu)


if __name__=='__main__':
    main()
