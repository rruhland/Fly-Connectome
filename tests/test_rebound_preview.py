from pathlib import Path
import shutil
import subprocess
import pytest

from scripts.continual.rebound_preview import play, ROOT, exchange

pytestmark = pytest.mark.skipif(not shutil.which('node'),reason='Node required for donor')


def test_public_shadow_preserves_original_motor():
    row = play.read(ROOT/'part-0.json.gz')[0]
    with play.engine('impact_receipt') as step, play.engine('rebound_preview') as estimate:
        shadow = exchange(estimate,False)
        for j,t in enumerate(row['trace']):
            before = step(None if j else 'online',t['obs'])
            after = shadow(None if j else 'base',t['obs'])
            for k in ('issued','steps','started','stopped','estimate','lag','measured'):
                assert after[k]==before[k]


def test_preview_cannot_relabel_or_roll_out_another_flight():
    subprocess.run(['node','-e',"""
        const {Preview}=require('./scripts/continual/rebound_preview.cjs');
        const {ready}=require('./scripts/continual/delayed_contacts.cjs');
        const assert=require('node:assert/strict');
        const p=new Preview('full');
        for(let i=0;i<32;i++) {
          const fit=i===1?{time:.1,velocity:[0,0,-2]}:i===6?{time:.4,velocity:[0,0,-1.6]}:null;
          p.observe(i/30,ready,fit);
          if(i<13) assert.equal(p.cue,null);
          else {
            assert.equal(p.cue.at,13/30);
            assert.equal(p.cue.index,12);
            assert.equal(p.cue.ratio,.8);
            assert.equal(p.cue.n,1);
          }
          assert.equal(p.count,Number(i>=6));
        }
    """],cwd=Path(__file__).resolve().parents[1],check=True)
