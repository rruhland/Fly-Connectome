import json
from pathlib import Path
import shutil
import subprocess

import pytest

from scripts.continual import repeat_settling as study, repeat_settling_score as score


def node(script):
    if not shutil.which('node'):
        pytest.skip('Node needed for the actuator model')
    return subprocess.check_output(['node','-e',script],cwd=Path(__file__).resolve().parents[1])


def test_nonoverlap_and_history():
    node("""
    const assert=require("node:assert/strict");
    const {Recurring}=require("./scripts/continual/repeat_settling.cjs");
    const {Residual,wave}=require("./scripts/continual/recorded_motion.cjs");
    const {step}=require("./scripts/continual/execution_memory.cjs");
    for(const s of [1,-1,0]) {
      const rec=new Recurring(s),once=new Residual(s);
      const observe=(i,x)=>{
        rec.observe(i,x*step);once.observe(i,x*step);
        for(const f of [0,.21,.6,1]) assert.deepEqual(rec.at(i+f),once.at(i+f));
      };
      for(let i=0;i<15;i++) observe(i,[0,4,4,0,0,6,6][i]??6);
      assert.equal(rec.events.length,1);
      assert.equal(rec.onset,2.21);
      observe(15,0);
      rec.observe(16,0);
      assert.equal(rec.events.length,2);
      assert.equal(rec.events[1].sign,-s);
      assert.ok((rec.events[1].t-rec.onset)*1000/30>wave.at(-1).t);
      assert.ok(rec.at(16.21).every(x=>!x));
      assert.ok(Math.abs(rec.at(17)[1]+once.at(3)[1])<1e-12);
      for(let j=17;j<100;j++) rec.observe(j,0);
      assert.equal(rec.events.length,2);
      assert.ok(rec.at(99).every(x=>!x));
    }
    """)


def test_negative_hold_evidence():
    logs=json.loads((study.ROOT/'holds.json').read_text())
    assert logs==json.loads(node('console.log(JSON.stringify(require("./scripts/continual/settling_holds.cjs").holds()))'))
    by_id={x['id']:x for x in logs}
    assert sum(len(x['triggers']) for x in logs)==22
    assert all(by_id[k]['tail']['observed']['reversals']==0 for k in (51,54))
    assert by_id[56]['tail']['observed']['reversals']==2
    assert by_id[51]['tail']['repeat']['reversals']>0
    for x in logs:
        assert all(b['t']-a['t']>=12 for a,b in zip(x['applied'],x['applied'][1:]))


def test_same_release_switches():
    table=json.loads((study.ROOT/'results.json').read_text())
    rows=sorted(table['records'],key=lambda r:r['seed'])
    assert len(rows)==96 and len(table['checks'])==32
    assert sum(len(list(study.plans(i))) for i in range(4))==56
    assert len({(r['kind'],r['flex'],r['seed']) for r in rows})==96
    for kind in ['single','repeat']:
        arms=[[r for r in rows if r['kind']==kind and r['flex']==f] for f in [False,True]]
        assert score.contrast(arms[1],arms[0])==table['effects'][kind]
    for row in table['checks']:
        for k in ('encoder','obs','command'):
            assert row[k] is None or row[k]>row['second_event_s']


def test_lost_thirds_change_timing():
    data=json.loads((study.ROOT/'results.json').read_text())
    table={(r['seed'],r['flex']):r for r in data['records'] if r['kind']=='single'}
    lost=data['effects']['single']['pair']['lost']
    assert len(lost)==12
    for seed in lost:
        rigid,flex=table[seed,False],table[seed,True]
        assert rigid['active'][1:3]==[True,True]
        assert flex['contacts'][2][3]<rigid['contacts'][2][3]
        assert flex['contacts'][2][0]<=50
