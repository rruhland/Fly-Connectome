import json
from pathlib import Path
import subprocess


def test_checked_substeps_and_controls():
    root=Path('artifacts/cl810_phase_motion')
    d=json.loads(subprocess.check_output(['node','scripts/continual/phase_motion_score.cjs']))
    assert d==json.loads((root/'results.json').read_text())
    assert len(d['checks'])==44 and sum(r['changed'] for r in d['checks'])==65
    assert all(r['peakCounts']<=2.00000001 for r in d['checks'])
    assert d['history']['hold']['quiet']['absoluteError']<d['history']['hold']['phase+']['absoluteError']


def test_phase_returns_to_zero_with_a_new_target():
    subprocess.run(['node','-e',"""
    const {Phase}=require('./scripts/continual/phase_motion.cjs');
    const assert=require('node:assert/strict');
    const p=new Phase(1,false);
    const norm=q=>Math.max(...q.map(Math.abs));
    p.advance([1,1,1]);
    assert.equal(norm(p.offset),0);
    p.advance([1,1,1]);
    const extra=p.offset;
    assert.ok(extra[0]<0 && extra[1]>0 && extra[2]<0);
    p.advance([-1,0,1]);
    assert.deepEqual(p.at(0),extra);
    assert.equal(norm(p.offset),0);
    """],check=True)
