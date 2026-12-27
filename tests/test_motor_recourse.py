import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from scripts.continual import motor_recourse as m, motor_recourse_screen as screen
from scripts.continual import motor_recourse_score as audit, gentle_return as gentle


def test_backwards_excludes_repeated_launch():
    # Inputs coincide, so all weight must go to the other seed.
    x = np.zeros((3,2))
    values = np.array([[[1.,8]],[[2.,9]],[[7.,1]]])
    np.testing.assert_allclose(m.backwards([5,5,6],x,values).ravel(),[4.,4.5,4.75])
    assert np.array_equal(m.kernel(x,x[0]),np.ones(3))


def test_late_marks_do_not_leak_into_decisions():
    def frame(t,y):
        return dict(obs=dict(samples=[dict(t=t,y=y)]),choice=dict(originalH=3.,ratio=.75),
                    opening=dict(time=.92,rise=1.,ratio=.6))
    e = dict(frames=[frame(.65,.01),frame(.69,.021),frame(.72,-.09)],
             cut=2,r=dict(start=1),stop=4,origin=[5,6,7])
    a,b = m.cues(e,[.3,.5,.7])
    e['frames'][-1]['obs']['samples'][0]['y'] = .2
    p,q = m.cues(e,[.3,.5,.7])
    np.testing.assert_array_equal(a,p)
    np.testing.assert_array_equal(b,q)
    e['cut'] = e['stop']
    assert m.cues(e,[.3,.5,.7])[1] is None
    assert m.cues(dict(frames=[]),[])==(None,None)


def test_decision_tables_and_continuous_rates_match_js():
    fit = screen.model([])
    script = """const {Policy}=require('./scripts/continual/motor_recourse.cjs');
    const rows=JSON.parse(require('node:fs').readFileSync(0));
    console.log(JSON.stringify(rows.map(r=>{
      const p=new Policy(r.mode);
      return r.inputs.map(row=>[p.read(...row),p.a,p.b??0]);
    })));"""
    rng = np.random.default_rng(1667)
    rows,answers = [],[]
    for mode in ('flex','reset','fixed','early'):
        for _ in range(4):
            e = dict(frames=[],origin=rng.uniform(-11,9,3).tolist(),cut=4,stop=8,r=dict(start=1))
            speed = rng.uniform(1.65,2.4)
            ratio = rng.uniform(.57,.86)
            opening = dict(time=.92,rise=speed*.55,ratio=.55)
            body = rng.uniform(.3,.6,3).tolist()
            inputs = []
            for j in range(7):
                h = 6.-j
                obs = dict(samples=[None if j==2 else dict(t=.60+.033*j,y=rng.uniform(-.024,.024))])
                c = dict(originalH=h,ratio=ratio if j>=3 else .55)
                e['frames'].append(dict(opening=opening,choice=c,obs=obs))
                inputs.append([h,speed,c['ratio'],body,e['origin'],obs,.92-2*speed*.55/m.motor.G,j>=3])
            a,b = screen.choose(fit,*m.cues(e,body),mode)
            e['x'] = np.zeros((7,35))
            change = m.rates(e,fit['early'][[a]],fit['late'][[b]])[0,:,2]
            rows.append(dict(mode=mode,inputs=inputs))
            answers.append([[v,a,b if j>=3 else 0] for j,v in enumerate(change)])
    actual = json.loads(subprocess.check_output(['node','-e',script],input=json.dumps(rows).encode()))
    np.testing.assert_allclose(actual,answers,rtol=0,atol=1.e-10)


def test_counterfactual_cross_and_film_audit():
    fit = json.loads(gzip.decompress((m.ROOT/'fit.json.gz').read_bytes()))
    assert np.array(fit['hits']).shape==(56,2,21,101)
    assert len(set(fit['seeds']))==44
    np.testing.assert_allclose(m.backwards(fit['seeds'],np.array(fit['revision']),
                  np.array(fit['credit'])),fit['backed'],atol=.0000051,rtol=0)
    data = json.loads((m.ROOT/'screen.json').read_bytes())
    assert screen.summary(data['rows'][:96])==data['stats']['screen']
    assert screen.summary(data['rows'][96:])==data['stats']['switch']
    assert data['stats']['switch']['flex']['lost']==0


def test_gentle_protocol_restores_settings():
    prior = gentle.gap.FIRST
    with gentle.config():
        assert gentle.gap.FIRST==166801
        for g in range(4):
            assert [gentle.level(g,i) for i in gentle.gap.OFFERS]==[.78,.78,.62,.62,.78,.78,None]
            for j in range(6):
                v,w = gentle.launch(166801+9*g+j)
                assert abs(v)<=.045 and all(abs(w)<=[5,2,2])
    assert gentle.gap.FIRST==prior==165201


def test_rendered_histories_grade_all_actual_offers():
    for sim,modes in ((audit.sim,audit.ACTIVE),(gentle,gentle.MODES)):
        totals = {k:0 for k in modes}
        for g in range(4):
            data = json.loads((sim.ROOT/f'check-{g}.json').read_bytes())
            assert m.src.pins(list(map(Path,data['pins'])))==data['pins']
            for k in modes:
                assert data['proof'][k]['reissued']==525
                for item,r in zip(data['rows'],audit.read(sim.path(g,k)),strict=True):
                    assert r['seed']==item['seed']
                    stop = next((t['obs']['now'] for t in r['trace'] if t['stopped']),np.inf)
                    n = 0
                    for c in r['contacts'][1:]:
                        if c['speed']<=.05 or c['rise']<.045 or c['time']>=stop:
                            break
                        n += 1
                    assert n==item[k]['hits']
                    totals[k] += n
                    if r['offer']==8:
                        assert not item[k]['active']
        stats = json.loads((sim.ROOT/'results.json').read_bytes())['stats']
        assert {k:stats[k]['hits'] for k in modes}==totals
