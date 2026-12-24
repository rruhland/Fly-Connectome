import json
import subprocess
from scripts.continual import feedback_control_score as audit


def test_acquisition_and_control_histories():
    g,h=audit.load(False)
    d=json.loads((audit.study.ROOT/'results.json').read_text())
    assert dict(audit.report(g),hashes=h)==d
    for i in range(4):
        j=6*i
        assert g['carry'][j]['memory']['episodes']==1
        assert g['carry'][j+5]['memory']['episodes']==6
        assert g['snapshot'][j+5]['memory']==g['carry'][j+1]['memory']
        assert g['reset'][j+5]['memory'] is None


def test_restart_during_actuator_switch():
    sim,study=audit.sim,audit.study
    for role in ['carry','snapshot','mismatch']:
        a,b=sim.play.read(study.path(role,2))[1:3]
        assert a['swap']!=b['swap'] and a['flex']!=b['flex']
        with sim.play.engine(study.SCRIPT) as engine:
            step=sim.motor.prior.exchange(study.exchange(engine,a['memory']),b['sign'],b['swap'])
            for t in b['trace']:
                out=step(role if t['i']==-15 else None,t['obs'])
                out.pop('steps')
                assert all(t[k]==v for k,v in out.items())
            assert engine('save',None)==b['memory']


def test_observation_evidence_and_no_self_target():
    subprocess.run(['node','-e',"""
      const {evidence,Feedback}=require('./scripts/continual/feedback_memory.cjs');
      const assert=require('node:assert/strict');
      const p={t:.1,z:.04,vz:.6},q={t:.13,z:.053,vz:.4};
      assert(evidence(p,q)>0);
      for(const x of [null,{...q,t:.1},{...q,t:.3},{...q,vz:-.2},{...q,z:.035}])
        assert.equal(evidence(p,x),null);
      const learner=new Feedback('carry');
      learner.before({samples:[p,q]});
      learner.cue={n:0,time:6/30,rise:1};
      learner.retrieve=()=>[.2,.1,.2];
      const raw={change:[.1,.2,0],pending:[0,0]}, read=()=>raw;
      const actual=learner.read(6,0,.2,raw,read);
      assert.notDeepEqual(actual.change,raw.change);
      function record() {learner.after({issued:[0,...actual.change,0],effect:{n:0},opening:null})}
      record();
      for(let t=1;t<=2;t++) {
        learner.before({samples:[]});
        learner.read(6-t,0,.2,raw,read);
        record();
      }
      assert.equal(learner.state.items.length,1);
      assert.deepEqual(learner.state.items[0].output,[0,0,0]);
      assert.equal(learner.state.items[0].weight,1);
    """],check=True)
