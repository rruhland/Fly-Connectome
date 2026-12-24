import json
import subprocess
from scripts.continual import table_tool_score as s


def test_prior_from_table_alone():
    blocks,hashes=s.blocks()
    d=json.loads((s.ROOT/'results.json').read_text())
    assert d['training']==hashes
    assert len(blocks)==4 and all(len(b)==8 for b in blocks)
    assert s.forecast(blocks,[])['bank']==d['bank']==json.loads((s.ROOT/'prior.json').read_text())
    assert s.summarize(d['records'])==(d['scores'],d['trim'],d['passed'])


def test_no_future_marks_or_outcomes():
    blocks,_=s.blocks()
    bout=blocks[1][0]
    full=s.forecast(blocks,[bout])['pred'][0]
    assert full[:16]==s.forecast(blocks,[bout[:16]])['pred'][0]
    assert all(abs(sum(t['prob'])-1)<1.e-9 for t in full)
    subprocess.run(['node','-e',"""
      const {Recall}=require('./scripts/continual/table_tool.cjs');
      const bank=require('./artifacts/cl758_table_tool/prior.json');
      const assert=require('node:assert/strict');
      const s=new Recall(bank);
      assert.throws(()=>s.add(.2,[0,0,0],[[.21,null]]),/Invalid delivery/);
    """],check=True)
