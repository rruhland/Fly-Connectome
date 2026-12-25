import json
import subprocess
import numpy as np
from scripts.continual import shaped_return as study


def test_shaped_returns_at_distant_limits_reach_origin_within_budget():
    program = """
const {response,shaper}=require('./scripts/continual/shaped_return.cjs');
const {step}=require('./scripts/continual/execution_memory.cjs');
const old=[-34,34,34,34,-34].map(v=>v*step);
const origin=[0,-11,-11,-11,0].map(v=>v*step);
const moves=[5,15,30,60].map(w=>{
  const move=response(origin,old,[shaper({gain:1,w,d:w*.1})]);
  return [old,...Array.from({length:30},(_,i)=>move(i,old))];
});
console.log(JSON.stringify({origin,moves}));
"""
    out = json.loads(subprocess.check_output(['node','-e',program],text=True))
    for v in out['moves']:
        assert abs(np.diff(v,axis=0)).max()<=720/4096
        assert v[-1]==out['origin']


def test_reconstruct_ready_metrics_including_still_windows():
    d = study.load(study.ROOT/'results.json',set())
    assert len(d['rows'])==52
    assert all(d[k]==v for k,v in study.grade(d['rows']).items())
    assert d['all']['own']['motion']['moving']<len(d['rows'])
