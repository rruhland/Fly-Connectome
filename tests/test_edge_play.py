import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts.continual import edge_track
from scripts.continual.edge_play_score import lateral,STEP


def node(code,packet):
    return json.loads(subprocess.check_output(['node','-e',
        """const {Track,adjust}=require('./scripts/continual/edge_play.cjs');
const input=JSON.parse(require('node:fs').readFileSync(0,'utf8'));"""+code],
        input=json.dumps(packet),text=True))


def test_live_projection_matches_replay_through_missing_marks():
    paths = sorted(Path('artifacts/cl1253_drop_start').glob('part-*.json.gz'))
    samples,expected = [],[]
    for path in paths:
        with gzip.open(path) as f:
            r = json.load(f)[0]
        eye = edge_track.Track(r['delay_ms']*.001)
        obs = [t['obs'] for t in r['trace']]
        obs[0] = dict(obs[0],delay=eye.delay)
        samples.append(obs)
        expected.append([eye.observe(x).get('track') for x in obs])
    actual = node("""console.log(JSON.stringify(input.map(rows=>{
      const eye=new Track();return rows.map(t=>eye.observe(t));})));""",samples)
    assert len(actual)==4
    for a,b in zip(actual,expected,strict=True):
        assert any(x is not None for x in b)
        for y,z in zip(a,b,strict=True):
            assert y==pytest.approx(z,abs=1.e-12) if z is not None else y is None


def test_bounded_response_matches_independent_solve():
    rng = np.random.default_rng(1260)
    packets = []
    for _ in range(64):
        old = rng.integers(-34,35,size=3)
        u = np.clip(old+rng.integers(-8,9,size=3),-34,34)
        q = dict(weights=rng.normal(.12,.08,(3,8)).tolist(),pending=[float(rng.uniform(-4,4))],h=rng.uniform(2,6))
        packets.append([q,(old*STEP).tolist(),(u*STEP).tolist(),rng.choice([-1.,1.])*.07,bool(rng.integers(2))])
    values = node('console.log(JSON.stringify(input.map(a=>adjust(...a))));',packets)
    changes = 0
    for (n,old,u,y,rev),v in zip(packets,values,strict=True):
        old,u = np.asarray(old)/STEP,np.asarray(u)/STEP
        pred,target,extra = lateral(n,y,old,u,rev)
        assert v['predicted']==pytest.approx(pred)
        assert v['target']==pytest.approx(target)
        out = np.asarray(v['after'])/STEP
        np.testing.assert_array_equal(out,np.clip(np.clip(np.floor(u+extra+.5),old-8,old+8),-34,34))
        assert max(abs(out-u))<=2
        changes += int(np.any(out!=u))
    assert changes>10


def test_no_command_without_evidence_or_time():
    args = [[n,[],[],v,False] for n,v in [(None,.06),({},None),({},.01),({'h':1},.07),({'h':7},.09)]]
    assert node('console.log(JSON.stringify(input.map(a=>adjust(...a))));',args)==[None]*5


def test_follow_only_learns_after_fractional_deadline_and_matches_dense_update():
    from scripts.continual import pose_forecast
    weights = json.loads(Path('artifacts/cl1261_pose_forecast/fit.json').read_text())['weights']
    learner = pose_forecast.Stream(weights)
    learner.start([0,0,0])
    note = dict(h=2.25,weights=np.full((3,8),.125).tolist(),pending=[.2],aim=.5,demand=.05)
    tape = [[0.,0.,0.],[.25,0.,0.],[.25,.25,0.],[.5,.5,0.],[1.,1.,0.]]
    outputs = node("""
      const {Memory}=require('./scripts/continual/follow_edge.cjs');
      const m=new Memory("adapt"), u=[.25,.25,.25];
      m.reset([0,0,0]);
      console.log(JSON.stringify(input.tape.map((q,i)=>{
        m.observe(q.reduce((a,b)=>a+b,0));
        return m.forecast(input.note,i?u:[0,0,0],u,.4,1);
      })));""",dict(note=note,tape=tape))
    for i,q in enumerate(tape):
        delivered = learner.observe(q,[.25]*3,note,{'alpha':.4},1,None)
        if i==0:
            assert outputs[i] is None
            continue
        result = outputs[i]
        assert result['seen']==learner.online.n==int(i>=4)
        assert result['shift']+result['base']==pytest.approx(learner.pending[-1][2]['pred']['online'])
        if i==4:
            assert delivered[0]['at']==3.25
            assert delivered[0]['target']==1.25
