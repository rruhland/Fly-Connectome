from pathlib import Path
import subprocess
from scripts.continual import shaft_control as study, shaft_control_score as audit


def test_original_and_target_only_change():
    subprocess.run(['node','-e',"""
      const assert=require("node:assert/strict");
      const {policy}=require("./scripts/continual/shaft_control.cjs");
      const {actor}=require("./scripts/continual/joint_moments.cjs");
      const {ready,degrees}=require("./scripts/continual/delayed_contacts.cjs");
      const {encoder,add}=require("./scripts/continual/action_identity.cjs");
      const raw=require("node:fs").readFileSync("artifacts/cl749_shaft_control/part-0.json.gz");
      const rows=JSON.parse(require("node:zlib").gunzipSync(raw));
      for(const r of rows.filter(x=>x.role==="original")) {
        const old=actor("online"), original=policy("original"),fallback=policy("center");
        for(const t of r.trace) {
          const q=encoder(add(ready,t.measured,1/degrees));
          const out=original(t.obs,q),base=old(t.obs,q),noView=fallback({...t.obs,shaft:null},q);
          assert.deepEqual(out.issued,base.issued);
          assert.deepEqual(out.issued,noView.issued);
          if(out.readout) assert.equal(out.readout.aim,out.readout.pitch);
        }
      }
    """],check=True,cwd=Path(__file__).resolve().parents[1])


def test_actuator_and_optical_controls():
    for i in range(4):
        path=study.ROOT/f'part-{i}.json.gz'
        for r in study.play.read(path):
            obs=list(study.shaft_view.estimates(r))
            assert any(obs) or not any(t['started'] for t in r['trace'])
            assert obs==[t['obs']['shaft'] for t in r['trace']]
            for t in r['trace']:
                if t['readout'] and t['obs']['shaft'] is None:
                    assert t['readout']['pitch']==t['readout']['aim']
