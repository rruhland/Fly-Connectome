from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest
from scripts.continual.motion_credit_score import predict


@pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')
def test_old_impulses_and_one_current_write():
    subprocess.run(['node','-e',"""
        const {Motion}=require('./scripts/continual/motion_credit.cjs');
        const assert=require('node:assert/strict');
        const a=new Motion();
        a.observe(0,true);
        a.accept(1);
        assert.deepEqual(a.influence(2),{gain:.25,pending:.5});
        a.observe(.5,true);
        assert.ok(Math.abs(a.weights[0]-.4)<1e-8);
        const frozen=a.weights.slice();
        a.accept(-1);
        assert.deepEqual(a.influence(2),{gain:.25,pending:-.25});
        assert.deepEqual(a.influence(2.5),{gain:.375,pending:-.25});
        a.observe(0,false);
        assert.deepEqual(a.weights,frozen);
    """],cwd=Path(__file__).resolve().parents[1],check=True)


def test_report_uses_past_observations_only():
    def row(i):
        return dict(started=True,stopped=False,measured=[0,i*.2,0,0,0],issued=[0,i*.3,0,0,0])
    rows = [row(i) for i in range(12)]
    partial,full = predict(rows[:6]),predict(rows)
    for name,values in partial.items():
        assert len(values)==4
        np.testing.assert_allclose(values,full[name][:4])
