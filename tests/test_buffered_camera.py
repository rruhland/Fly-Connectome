import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import buffered_camera as delayed, opening_tree as fit
from scripts.continual import opening_tree_play as fresh, opening_tree_score as score
from scripts.continual import opening_replication as replica, shared_opening_score as shared


def test_clock_allows_visibility_change_but_detects_wrong_delay():
    ref = [[.2,.004,.16,.18]]
    a = [[.2,.004,.14,.16],[.3,.004,.24,.26]]
    delayed.check_clock([a],[ref],.02)
    score.check_age(a,ref,.02)
    with pytest.raises(AssertionError):
        delayed.check_clock([a],[ref],0.)
    with pytest.raises(AssertionError):
        score.check_age(a,ref,.025)
    with pytest.raises(AssertionError):
        delayed.check_clock([[[.205,.004,.145,.165]]],[ref],.02)
    a[1][3] += .001
    with pytest.raises(AssertionError):
        score.check_age(a,ref,.02)


def test_batch_fit_ignores_erased_and_reversed_history():
    saved = json.loads((fresh.ROOT/'fit.json').read_bytes())
    x,late,n = fit.samples([])
    assert x.shape==(45,5) and n.shape==(45,2,3,21,101)
    z = fit.utility(n)
    tree = fit.fit(x,late,z)
    assert tree==saved['tree']==saved['no_memory']==fit.fit(x,late,z,range(3))
    x[:,3] *= -1
    assert tree==fit.fit(x,late,z)


def test_tree_javascript_freezes_opening_and_first_revision():
    saved = json.loads((fresh.ROOT/'fit.json').read_bytes())
    tree = saved['tree']
    script = """const {Policy}=require('./scripts/continual/opening_tree.cjs');
    const rows=JSON.parse(require('node:fs').readFileSync(0));
    console.log(JSON.stringify(rows.map(([trim,h,ratio])=>{
      const p=new Policy('flex');
      function act(h,r,b){
        p.read(h,2,r,[0,0,0],[trim,trim,trim],{samples:[]},0,b);
        return [p.a,p.b];
      }
      return [act(h,.55,false),act(h-4,ratio,true),act(h-6,1.42-ratio,true)];
    })));"""
    rows = [[t,h,r] for h in [7,tree['cut'],9] for t in [-6,5.5,8] for r in [.61,.71,.8]]
    actual = json.loads(subprocess.check_output(['node','-e',script],input=json.dumps(rows).encode()))
    for row,(t,h,r) in zip(actual,rows,strict=True):
        leaf = fit.decide(tree,[t,h])
        a,b = leaf['a'],leaf['b'][int(r>saved['threshold'])]
        assert row==[[a,None],[a,b],[a,b]]


def test_new_camera_and_law_config_restored():
    roster = fresh.roster
    original = roster.FIRST
    with fresh.config(),roster.config():
        assert fresh.gap.FIRST==167801
        for g in range(4):
            low,high = (.62,.78) if g in (1,2) else (.78,.62)
            assert [fresh.gap.level(g,i) for i in fresh.gap.OFFERS]==[low,low,high,high,low,low,None]
            v,w = fresh.launch(167801+9*g)
            assert abs(v)<=(.075 if g%2 else .05)
            assert all(abs(w)<=[23 if g%2 else 6,3,3])
    assert roster.FIRST==original==166801


@pytest.mark.parametrize('sim,modes,replay',[
    (delayed,delayed.NORMAL+delayed.MODES,('span','nominal')),
    (fresh,fresh.MODES,fresh.MODES),
    (shared,shared.ALL,shared.MODES),
    (replica,replica.MODES,replica.MODES)])
def test_launch_level_evidence_and_held_negatives(sim,modes,replay):
    data = json.loads((sim.ROOT/'results.json').read_bytes())
    assert sim.src.pins(list(map(Path,data['pins'])))==data['pins']
    for g in range(4):
        report = json.loads((sim.ROOT/f'check-{g}.json').read_bytes())
        assert sim.src.pins(list(map(Path,report['pins'])))==report['pins']
        for mode in modes:
            if mode in replay:
                assert report['proof'][mode]['reissued']==525
            scores = []
            for item,r in zip(report['rows'],score.read(sim.path(g,mode)),strict=True):
                assert r['seed']==item['seed']
                if r['offer']==8:
                    assert not any(t['started'] for t in r['trace'])
                    continue
                stop = next((t['obs']['now'] for t in r['trace'] if t['stopped']),np.inf)
                n = 0
                for c in r['contacts'][1:]:
                    if c['speed']<=.05 or c['rise']<.045 or c['time']>=stop:
                        break
                    n += 1
                assert n==item[mode]['hits']
                scores.append(n)
            assert len(scores)==6 and sum(scores)==data['stats'][mode]['by_room'][g]
    for mode in modes:
        s = data['stats'][mode]
        assert s['hits']==sum(s['by_room'])==sum(s['by_level'])==sum(s['phases'])


def test_new_roster_changes_assignment_and_keeps_shared_effort():
    with replica.config():
        assert fresh.FIRST==168401 and fresh.AGE==replica.AGE
        for g in range(4):
            assert fresh.level(g,0)==fresh.level(g,5)!=fresh.level(g,3)
            assert fresh.level(g,0)==(.62 if g in (0,3) else .78)
    assert fresh.FIRST==167801
    saved = json.loads((shared.ROOT/'fit.json').read_bytes())
    x,late,n = fit.samples([])
    assert fit.fit(x,late,fit.utility(n),cols=())==saved['tree']
    lock = json.loads((replica.ROOT/'fit.json').read_bytes())
    assert lock['tree']==saved['tree'] and 'children' not in lock['tree']
    assert shared.src.pins(list(map(Path,lock['pins'])))==lock['pins']


def test_margins_require_speed_and_stop_at_first_failure():
    from scripts.continual import opening_margin as margin
    row = dict(trace=[dict(stopped=True,obs=dict(now=.5))],contacts=[
        {},dict(speed=.06,rise=.045,time=.2),dict(speed=.05,rise=.09,time=.3),
        dict(speed=.2,rise=.1,time=.5)])
    assert margin.count(row,45)==1 and margin.count(row,46)==0
    row['contacts'][1]['rise'] = .060
    row['contacts'][2]['speed'] = .051
    assert margin.count(row,60)==2
    d = json.loads((replica.ROOT/'margins.json').read_bytes())
    for k,sim in zip(d['panels'],[shared,replica],strict=True):
        assert margin.panel(sim,[])==d['panels'][k]
        for group in d['panels'][k].values():
            assert np.all(np.diff(group['counts'],axis=0)<=0)
